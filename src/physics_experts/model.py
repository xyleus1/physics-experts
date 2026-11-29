"""A compact physics encoder for Bagel's action expert."""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

TIME, VIEWS, HEIGHT, WIDTH = 4, 3, 64, 96
ARMS = ("ordinary", "encoder_only", "physics")


def prepare_rgb(frames: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Prepare up to four causal RGB triplets, oldest first, in head/left/right order."""
    frames = list(frames)[-TIME:]
    if not frames:
        raise ValueError("At least one observed camera triplet is required")
    samples = []
    for triplet in frames:
        if len(triplet) != VIEWS:
            raise ValueError("Each observation needs head, left wrist and right wrist RGB")
        resized = []
        for camera in triplet:
            image = np.asarray(camera)
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("Expected native uint8 HWC RGB")
            thumbnail = Image.fromarray(image).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            resized.append(np.asarray(thumbnail).transpose(2, 0, 1))
        samples.append(np.stack(resized))
    padding = TIME - len(samples)
    return np.stack([samples[0]] * padding + samples), np.arange(TIME) >= padding


class PhysicsAdapter(nn.Module):
    """Only the small adapter parameters are saved. The effect head is training-only."""

    def __init__(self, action_hidden=1024, arm="physics", rank=8, *, training_head=True):
        super().__init__()
        if arm not in ARMS or action_hidden <= 0 or rank <= 0:
            raise ValueError("Invalid physics adapter configuration")
        self.arm, self.action_hidden, self.rank = arm, action_hidden, rank
        self.uses_rgb = arm != "ordinary"
        self.down = nn.Linear(action_hidden, rank, bias=False)
        self.up = nn.Linear(rank, 16, bias=False)
        nn.init.zeros_(self.up.weight)
        self._head_hook = None
        self._installed_head_id = None
        if self.uses_rgb:
            self.visual = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 3)),
                nn.Flatten(),
            )
            self.encoder = nn.Sequential(
                nn.Linear(TIME * VIEWS * 32 * 2 * 3 + TIME, 128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
            )
            self.fusion = nn.Linear(64, action_hidden, bias=False)
            nn.init.zeros_(self.fusion.weight)
        if arm == "physics" and training_head:
            self.effect_head = nn.Sequential(
                nn.Linear(64 + 16 + 16 * 16, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
                nn.Linear(256, 3),
            )
            self.register_buffer("command_mean", torch.zeros(16))
            self.register_buffer("command_scale", torch.ones(16))
            self.register_buffer("state_mean", torch.zeros(16))
            self.register_buffer("state_scale", torch.ones(16))

    def install_action_head(self, action_expert):
        """Attach the trainable low-rank residual to the existing action velocity head."""
        head = action_expert.head
        if not isinstance(head, nn.Linear) or (head.in_features, head.out_features) != (
            self.action_hidden,
            16,
        ):
            raise ValueError("Incompatible Bagel action output head")
        if self._installed_head_id == id(head):
            return
        if self._head_hook is not None:
            self._head_hook.remove()

        def residual(_module, args, output):
            update = self.up(self.down(args[0].to(dtype=self.down.weight.dtype)))
            return output + update.to(dtype=output.dtype)

        self._head_hook = head.register_forward_hook(residual)
        self._installed_head_id = id(head)

    def encode_rgb(self, rgb, valid=None):
        if not self.uses_rgb:
            raise ValueError("The ordinary corrective-imitation arm accepts no physics features")
        if rgb.ndim != 6 or tuple(rgb.shape[1:]) != (TIME, VIEWS, 3, HEIGHT, WIDTH):
            raise ValueError("Expected [batch,4,3 cameras,3 channels,64,96] RGB")
        floating_rgb = rgb.to(dtype=self.visual[0].weight.dtype)
        if rgb.dtype == torch.uint8:
            floating_rgb = floating_rgb / 255.0
        elif not rgb.is_floating_point():
            raise ValueError("Expected uint8 or floating RGB in [0,1]")
        if valid is None:
            valid = torch.ones(rgb.shape[:2], dtype=torch.bool, device=rgb.device)
        if valid.shape != rgb.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected a boolean [batch,4] frame-validity mask")
        views = self.visual(floating_rgb.flatten(0, 2)).reshape(rgb.shape[0], TIME, -1)
        views = views * valid.unsqueeze(-1)
        return self.encoder(torch.cat((views.flatten(1), valid.to(views.dtype)), dim=1))

    def project_action_tokens(self, encoded):
        return self.fusion(encoded)

    def predict_effect(self, encoded, state, commands):
        """Terminal displacement in units of 7 mm, 7 mm and 7 degrees."""
        commands = (commands - self.command_mean) / self.command_scale
        state = (state - self.state_mean) / self.state_scale
        return self.effect_head(torch.cat((encoded, state, commands.flatten(1)), dim=1))


def save_policy_adapter(adapter, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(descriptor)
    try:
        deployment = {
            k: v
            for k, v in adapter.state_dict().items()
            if not k.startswith(("effect_head.", "state_", "command_"))
        }
        torch.save(
            {
                "format_version": 1,
                "action_hidden": adapter.action_hidden,
                "arm": adapter.arm,
                "rank": adapter.rank,
                "adapter": deployment,
                "metadata": metadata,
            },
            temporary,
        )
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_policy_adapter(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("Unsupported physics policy adapter format")
    adapter = PhysicsAdapter(
        payload["action_hidden"], payload["arm"], payload["rank"], training_head=False
    )
    adapter.load_state_dict(payload["adapter"], strict=True)
    return adapter.to(device).eval()
