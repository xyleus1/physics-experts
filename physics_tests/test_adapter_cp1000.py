"""CPU coverage of the cp1000 policy boundary; no checkpoint or simulator needed."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/bagel/src"))
sys.path.insert(0, str(ROOT / "src"))
from bagel_robotics.inference.policy import RoboDojoVPP2Policy
from bagel_robotics.inference.temporal_ensemble import TemporalEnsemble

from physics_experts.model import PhysicsAdapter


def test_cached_flow_bias_has_gradients_and_zero_is_stock():
    from bagel_robotics.models.backbone.wan21_14b.action_dit import ActionDiT
    from bagel_robotics.models.backbone.wan21_14b.vpp2 import VPP2

    action = ActionDiT(
        hidden_dim=16,
        action_dim=16,
        ffn_dim=32,
        text_dim=8,
        freq_dim=8,
        eps=1e-6,
        num_heads=1,
        attn_head_dim=16,
        num_layers=0,
    )
    action.requires_grad_(False)
    shell = SimpleNamespace(
        action_expert=action,
        mot=SimpleNamespace(forward_action_with_video_cache=lambda **kw: kw["action_tokens"]),
        _build_action_video_conditioning_mask=lambda t: None,
        _build_action_clean_first_frame_conditioning_mask=lambda t: None,
    )
    inputs = {
        "latents_action": torch.randn(1, 32, 16),
        "timestep_action": torch.ones(1),
        "context": torch.randn(1, 2, 8),
        "context_mask": torch.ones(1, 2, dtype=torch.bool),
        "video_kv_cache": [],
        "attention_mask": torch.ones(2, 2),
        "video_seq_len": 2,
    }
    shell.predict_action_noise_with_cache = lambda **kw: VPP2.predict_action_noise_with_cache(
        shell, **kw
    )
    stock = VPP2._predict_action_noise_with_cache(shell, **inputs)
    adapter = PhysicsAdapter(action_hidden=16)
    adapter.install_action_head(action)
    embedding = torch.ones(1, 64)
    trained = shell.predict_action_noise_with_cache(
        **inputs, physics_token_bias=adapter.project_action_tokens(embedding)
    )
    assert torch.equal(stock, trained)
    trained.sum().backward()
    assert adapter.fusion.weight.grad.abs().sum() > 0
    assert adapter.up.weight.grad.abs().sum() > 0
    with torch.no_grad():
        adapter.fusion.weight.fill_(0.1)
    changed = VPP2._predict_action_noise_with_cache(
        shell, **inputs, physics_token_bias=adapter.project_action_tokens(embedding)
    )
    assert not torch.equal(stock, changed)
    assert not changed.requires_grad


def test_four_causal_views_are_per_environment_and_clear_on_reset():
    policy = RoboDojoVPP2Policy.__new__(RoboDojoVPP2Policy)
    policy.physics_adapter = SimpleNamespace(uses_rgb=True)
    policy.history_condition_frames = 0
    policy._latest_image_by_env = {}
    policy._physics_frames_by_env = {}
    policy._compose_observation_image = lambda obs: None

    def observe(env_idx, value):
        images = {
            name: {"rgb": np.full((7, 11, 3), value + i, np.uint8)}
            for i, name in enumerate(("head_camera", "left_camera", "right_camera"))
        }
        policy.observe({"env_idx": env_idx, "observation": images})

    observe(1, 30)
    for value in range(6):
        observe(0, value)
    images, valid = policy._physics_input(0)
    assert images[:, 0, 0, 0, 0].tolist() == [2, 3, 4, 5]
    assert valid.tolist() == [True] * 4
    images, valid = policy._physics_input(1)
    assert images[-1, :, 0, 0, 0].tolist() == [30, 31, 32]
    assert valid.tolist() == [False, False, False, True]
    policy.reset_env(0)
    with pytest.raises(ValueError, match="Collect RGB"):
        policy._physics_input(0)
    assert 1 in policy._physics_frames_by_env
    policy.reset()
    assert not policy._physics_frames_by_env


def test_replay_capture_preserves_raw_second_replan_and_native_commands(monkeypatch, tmp_path):
    # Only the unrelated XPolicyLab import boundary needs substituting on a CPU workstation.
    try:
        importlib.import_module("XPolicyLab.model_template")
    except ModuleNotFoundError:
        template = ModuleType("XPolicyLab.model_template")
        template.ModelTemplate = object
        processing = ModuleType("XPolicyLab.utils.process_data")
        processing.get_robot_action_dim_info = lambda _: None
        monkeypatch.setitem(sys.modules, template.__name__, template)
        monkeypatch.setitem(sys.modules, processing.__name__, processing)
    Model = importlib.import_module("bagel_robotics.inference.robodojo").Model
    engine = Model.__new__(Model)
    engine._ensemble_by_virtual = {}
    engine._physics_anchor_dir = tmp_path
    engine._client_key = lambda: ("client", "test")
    rng = np.random.default_rng(17)
    chunks = [rng.standard_normal((32, 16)).astype(np.float32) for _ in range(2)]
    reference = TemporalEnsemble()
    for i, chunk in enumerate(chunks):
        expected = reference.apply(chunk)
        engine.model = SimpleNamespace(
            base_seed=17,
            video_seed_offset=1000003,
            _inference_index_by_env={0: i + 1},
            _infer_action_chunk=lambda *a, chunk=chunk, **kw: (chunk, {}),
        )
        reply = engine._infer_actions({"env_idx": 0}, "push", capture_anchor=True)
        assert np.array_equal(reply["raw_chunk"], chunk)
        assert np.array_equal(reply["prefix"], expected)
        if i == 0:
            assert reply["previous_raw_chunk"] is None
        else:
            np.testing.assert_array_equal(reply["previous_raw_chunk"], chunks[0])
        actions = np.stack([np.concatenate(list(row.values())) for row in reply["actions"]])
        np.testing.assert_array_equal(actions, expected)
        with np.load(next(tmp_path.rglob(f"replan_{i:06d}.npz")), allow_pickle=False) as recorded:
            np.testing.assert_array_equal(recorded["prefix"], expected)
            assert int(recorded["action_seed"]) == 17 + i
            assert recorded["old_aligned"].shape == ((0, 16) if i == 0 else (16, 16))


def test_snapshot_rebuilds_history_and_encodes_once_for_replan():
    policy = RoboDojoVPP2Policy.__new__(RoboDojoVPP2Policy)
    calls = []

    def predict(**payload):
        calls.append(payload)
        if payload.get("return_action_condition"):
            return {"context": payload["condition_video"]}
        return {"action": torch.zeros(32, 16)}

    policy.model = SimpleNamespace(infer_action=predict, device="cpu", torch_dtype=torch.float32)
    history = [
        (step, torch.full((3, 240, 416), step, dtype=torch.uint8)) for step in [0, 1, 26, 51]
    ]
    policy._history_by_env = {4: history}
    policy._history_anchor_by_env = {4: history[0][1]}
    policy._history_step_by_env = {4: 51}
    policy._latest_image_by_env = {4: torch.zeros(1, 3, 240, 416)}
    cameras = tuple(np.zeros((7, 11, 3), dtype=np.uint8) for _ in range(3))
    policy._physics_frames_by_env = {4: [cameras]}
    policy._inference_index_by_env = {}
    policy._inference_index = 0
    policy.base_seed, policy.video_seed_offset = 1, 1000003
    policy.history_condition_frames, policy.history_stride = 8, 25
    policy.action_horizon, policy.num_video_frames = 32, 17
    policy.num_inference_steps, policy.sigma_shift = 10, 1.0
    policy.negative_prompt, policy.text_cfg_scale = "", 1.0
    policy.rand_device, policy.tiled = "cpu", False
    policy.visual_planning_output_root = None
    policy.output_action_dim = 16
    policy._normalize_state = torch.as_tensor
    policy._denormalize_action = lambda x: x.numpy()[None]
    ee16 = np.arange(16, dtype=np.float32)
    obs = {"env_idx": 4, "joint_action": {"vector": ee16}}
    encoded = []

    def encode(rgb, valid):
        encoded.append(rgb)
        return torch.ones(1, 16)

    policy.physics_adapter = SimpleNamespace(
        uses_rgb=True, encode_rgb=encode, project_action_tokens=lambda x: x
    )
    _, snapshot = policy._infer_action_chunk(obs, "push", capture_anchor=True)
    assert len(encoded) == len(calls) == 1
    assert calls[0]["physics_token_bias"].shape == (1, 16)
    assert snapshot["cp_history"][:, 0, 0, 0].tolist() == [0, 0, 0, 0, 0, 0, 1, 26, 51]
    assert snapshot["video_seed"] == 1000004
    restored = policy.prepare_training_cache_from_frames(
        snapshot["cp_image"],
        snapshot["cp_history"],
        snapshot["state"],
        snapshot["instruction"],
        action_seed=snapshot["action_seed"],
        video_seed=snapshot["video_seed"],
    )
    assert torch.equal(restored["context"], calls[0]["condition_video"])
    assert torch.equal(calls[1]["proprio"], calls[0]["proprio"])
    assert len(encoded) == policy._inference_index == 1


def test_cache_from_frames_matches_sampler_kv_for_fixed_seeds():
    """Run real tiny Bagel attention and Euler integration with lightweight sensory encoders."""
    from bagel_robotics.inference.data import DEFAULT_PROMPT
    from bagel_robotics.models.backbone.wan21_14b.action_dit import ActionDiT
    from bagel_robotics.models.backbone.wan21_14b.mot import MoT
    from bagel_robotics.models.backbone.wan21_14b.vpp2 import VPP2
    from bagel_robotics.models.backbone.wan21_14b.wan_video_dit import WanVideoDiT

    common = {
        "hidden_dim": 16,
        "ffn_dim": 32,
        "text_dim": 8,
        "freq_dim": 8,
        "num_heads": 1,
        "attn_head_dim": 16,
        "num_layers": 1,
    }
    video = WanVideoDiT(**common, video_attention_mask_mode="bidirectional")
    action = ActionDiT(action_dim=16, eps=1e-6, **common)
    vae = torch.nn.Identity()
    vae.temporal_downsample_factor = 4
    model = VPP2(
        video,
        action,
        MoT({"video": video, "action": action}),
        vae,
        text_dim=8,
        proprio_dim=16,
        action_visible_video_frames=5,
    )
    model.encode_prompt = lambda _: (torch.ones(1, 2, 8), torch.ones(1, 2, dtype=torch.bool))
    model._encode_separate_condition_latents = lambda frames, **kw: (
        frames[:, :1, ::4, :2, :2].expand(1, 16, 3, 2, 2).contiguous()
    )
    model._encode_clip_fea_from_video = lambda _: torch.zeros(1, 257, 1280)

    policy = RoboDojoVPP2Policy.__new__(RoboDojoVPP2Policy)
    policy.model, policy.action_horizon, policy.num_video_frames = model, 32, 17
    policy.rand_device, policy.tiled = "cpu", False
    policy._normalize_state = torch.as_tensor
    history = np.broadcast_to(
        np.arange(9, dtype=np.uint8)[:, None, None, None], (9, 240, 416, 3)
    ).copy()
    current = history[-1]
    state = np.arange(16, dtype=np.float32)
    received = []
    predict = model._predict_action_noise_with_cache

    def observe_step(**inputs):
        received.append(inputs)
        return predict(**inputs)

    model._predict_action_noise_with_cache = observe_step
    for action_seed in (3, 4):
        video_seed = action_seed + 1000003
        condition = (
            torch.from_numpy(history).permute(3, 0, 1, 2).float().div(255).mul(2).sub(1)[None]
        )
        sampled = model.infer_action(
            prompt=DEFAULT_PROMPT.format(task="push"),
            input_image=condition[:, :, -1],
            condition_video=condition,
            proprio=torch.from_numpy(state),
            action_horizon=32,
            seed=action_seed,
            video_seed=video_seed,
            num_inference_steps=10,
            sigma_shift=1.0,
        )
        assert sampled["action"].shape == (32, 16) and len(received) == 10
        restored = policy.prepare_training_cache_from_frames(
            current, history, state, "push", action_seed=action_seed, video_seed=video_seed
        )
        assert len(received) == 10  # The offline prefill never enters the action loop.
        for key in ("context", "context_mask", "attention_mask"):
            assert torch.equal(restored[key], received[0][key])
        assert restored["video_seq_len"] == received[0]["video_seq_len"] == 5
        for key in ("k", "v"):
            assert torch.equal(
                restored["video_kv_cache"][0][key], received[0]["video_kv_cache"][0][key]
            )
        received.clear()
