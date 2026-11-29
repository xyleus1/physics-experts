"""Small deterministic checks of the actual trainer without cp1000 weight files."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "bagel" / "src"))

from physics_experts.model import (
    PhysicsAdapter,
    load_policy_adapter,
    prepare_rgb,
    save_policy_adapter,
)
from physics_experts.training import effect_objective, fit
from physics_experts.training_data import load_training_data, raw_winning_target


def test_causal_frames_and_masks():
    frames = [
        tuple(np.full((12, 8, 3), time * 3 + camera, np.uint8) for camera in range(3))
        for time in range(2)
    ]
    rgb, valid = prepare_rgb(frames)
    assert rgb.shape == (4, 3, 3, 64, 96)
    assert valid.tolist() == [False, False, True, True]
    assert rgb[-1, :, 0, 0, 0].tolist() == [3, 4, 5]
    assert np.array_equal(rgb[0], rgb[2])
    adapter = PhysicsAdapter(action_hidden=8)
    first = adapter.encode_rgb(torch.from_numpy(rgb[None]), torch.from_numpy(valid[None]))
    rgb[:2] = 255
    padded = adapter.encode_rgb(torch.from_numpy(rgb[None]), torch.from_numpy(valid[None]))
    torch.testing.assert_close(first, padded)


@pytest.mark.parametrize("has_previous", [True, False])
def test_winning_target_enforces_ensemble_contract(has_previous):
    raw = np.ones((32, 16), dtype=np.float32)
    prior = np.full((16, 16), 0.5, dtype=np.float32)
    nominal = 0.9 * raw[:16] + 0.1 * prior if has_previous else raw[:16]
    issued = nominal.copy()
    issued[2:14, 8] += 0.004
    target = raw_winning_target(raw, nominal, issued, has_previous)
    effective = 0.9 * target[:16] + 0.1 * prior if has_previous else target[:16]
    np.testing.assert_allclose(effective, issued, atol=1e-7)
    np.testing.assert_array_equal(target[16:], raw[16:])
    issued[1, 3] += 0.1
    with pytest.raises(ValueError, match="XY edits"):
        raw_winning_target(raw, nominal, issued, has_previous)


def test_effect_loss_wraps_angles():
    actual = torch.tensor([[0.0, 0.0, np.pi - 0.01], [0.0, 0.0, -np.pi + 0.01]])
    predicted = actual.clone()
    predicted[:, 2] += 2 * torch.pi
    predicted /= torch.tensor([0.007, 0.007, np.deg2rad(7)])
    assert effect_objective(predicted, actual, [(0, 1)]).item() < 1e-9


class TinyPolicy:
    """Exercise the published cache/token/velocity interfaces with trainable inputs."""

    def __init__(self):
        model = nn.Module()
        model.action_expert = nn.Module()
        model.action_expert.head = nn.Linear(8, 16)
        model.action_input = nn.Linear(16, 8)
        model.device, model.torch_dtype = "cpu", torch.float32
        model.train_action_scheduler = SimpleNamespace(
            sample_training_t=lambda **kw: torch.tensor([0.5]),
            add_noise=lambda clean, noise, t: (clean + noise) / 2,
            training_target=lambda clean, noise, t: noise - clean,
            training_weight=lambda t: torch.ones_like(t),
        )

        def predict(*, latents_action, timestep_action, physics_token_bias, cache_tag):
            assert cache_tag == 1
            hidden = model.action_input(latents_action)
            if physics_token_bias is not None:
                hidden = hidden + physics_token_bias[:, None]
            return model.action_expert.head(hidden)

        model.predict_action_noise_with_cache = predict
        self.model = model

    def prepare_training_cache_from_frames(self, *args, action_seed, video_seed):
        assert not torch.is_grad_enabled()
        assert (action_seed, video_seed) == (1, 1000004)
        return {"cache_tag": 1}

    def normalize_action(self, raw):
        return torch.from_numpy(raw)[None]


def build_record(run, split):
    directory = run / f"layout-{split}"
    directory.mkdir()
    raw = np.zeros((32, 16), np.float32)
    prefix = raw[:16].copy()
    plus = prefix.copy()
    plus[:, 0] += 0.004
    pixels = np.zeros((4, 3, 3, 64, 96), np.uint8)
    np.savez(
        directory / "anchor.npz",
        rgb=pixels,
        rgb_valid=np.ones(4, bool),
        state=prefix[0],
        raw_chunk=raw,
        nominal_prefix=prefix,
        has_previous=False,
        cp_image=pixels[0, 0],
        cp_history=pixels[:, 0],
        instruction="push",
        action_seed=1,
        video_seed=1000004,
        goal=np.array([0.01, 0.0, 0.0]),
    )
    winner = "probe_4mm_0_plus"
    records = []
    for name, commands, displacement in (
        ("nominal_a", prefix, 0.0),
        ("nominal_b", prefix, 0.0001),
        (winner, plus, 0.008),
        ("probe_4mm_0_minus", -plus, -0.002),
        ("confirmed_winner", plus, 0.0081),
    ):
        archive = f"branch-{name}.npz"
        effect = np.array([displacement, 0, 0], np.float32)
        np.savez(
            directory / archive,
            commands=commands,
            effect=effect,
            start_pose=np.zeros(3),
            end_pose=effect,
        )
        records.append(
            json.dumps(
                {
                    "name": name,
                    "valid": True,
                    "archive": archive,
                    "executed_count": 16,
                    "lift": False,
                    "contact_mode": "left",
                }
            )
        )
    (directory / "branches.jsonl").write_text("\n".join(records))
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "layout_hash": split,
                "split": split,
                "winner_source": winner,
                "layout_id": 0,
                "winner_confirmed": True,
                "repeat_valid": True,
                "status": "complete",
                "counts": {"approach_commands": 16, "replay_commands": 64, "branch_commands": 80},
            }
        )
    )
    return directory


@pytest.mark.parametrize("arm", ["ordinary", "encoder_only", "physics"])
def test_train_and_reload_three_arms(tmp_path, arm):
    build_record(tmp_path, "train")
    build_record(tmp_path, "locked_test")
    anchors, costs = load_training_data(tmp_path)
    assert len(anchors) == 1 and len(anchors[0].pairs) == 1
    assert costs["train_commands_charged"] == 160
    torch.manual_seed(3)
    policy, adapter = TinyPolicy(), PhysicsAdapter(action_hidden=8, arm=arm, rank=2)
    frozen = {key: p.detach().clone() for key, p in policy.model.named_parameters()}
    x = torch.randn(2, 8)
    stock = policy.model.action_expert.head(x)
    adapter.install_action_head(policy.model.action_expert)
    assert torch.equal(stock, policy.model.action_expert.head(x))
    if adapter.uses_rgb:
        assert not adapter.project_action_tokens(torch.randn(2, 64)).count_nonzero()
    encoder_before = adapter.encoder[0].weight.detach().clone() if adapter.uses_rgb else None
    summary = fit(policy, adapter, anchors, epochs=2, lr=0.001, seed=5, device="cpu")
    assert summary["flow_updates"] == 2 and summary["effect_updates"] == (
        2 if arm == "physics" else 0
    )
    for key, p in policy.model.named_parameters():
        assert torch.equal(p, frozen[key]) and p.grad is None
    assert adapter.up.weight.count_nonzero()
    if adapter.uses_rgb:
        assert adapter.fusion.weight.count_nonzero()
        assert not torch.equal(adapter.encoder[0].weight, encoder_before)
    destination = tmp_path / "adapter.pt"
    save_policy_adapter(adapter, destination, {"seed": 5})
    restored = load_policy_adapter(destination)
    assert restored.arm == arm
    assert not hasattr(restored, "effect_head")
    for key, weight in restored.state_dict().items():
        assert torch.equal(weight, adapter.state_dict()[key])


def test_reject_invalid_labels_and_count_interrupted_attempts(tmp_path):
    first = build_record(tmp_path, "train")
    second = tmp_path / "layout-failed"
    second.mkdir()
    (second / "manifest.json").write_text(
        json.dumps(
            {
                "layout_hash": "other",
                "layout_id": 1,
                "split": "train",
                "status": "interrupted",
                "counts": {"approach_commands": 12, "replay_commands": 0, "branch_commands": 0},
            }
        )
    )
    assert load_training_data(tmp_path)[1]["train_commands_charged"] == 172
    rows = [json.loads(line) for line in (first / "branches.jsonl").read_text().splitlines()]
    for row in rows:
        row["contact_mode"] = None
    (first / "branches.jsonl").write_text("\n".join(map(json.dumps, rows)))
    anchor = load_training_data(tmp_path)[0][0]
    assert len(anchor.pairs) == 1 and anchor.pair_contact_counts == {
        "unknown": 1,
        "matched": 0,
        "different": 0,
    }
    rows[-1]["lift"] = True
    (first / "branches.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="confirmed"):
        load_training_data(tmp_path)


def test_logged_ensemble_must_match_source(tmp_path):
    directory = build_record(tmp_path, "train")
    path = directory / "anchor.npz"
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays["raw_chunk"][10, 1] = 0.1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="logged nominal"):
        load_training_data(tmp_path)


def test_budget_prefix_and_duplicate_layout_hashes(tmp_path):
    first = build_record(tmp_path, "train")
    late = tmp_path / "layout-late"
    late.mkdir()
    manifest = json.loads((first / "manifest.json").read_text())
    manifest.update(layout_id=1, layout_hash="new-layout", status="interrupted")
    manifest["counts"]["approach_commands"] = 18000
    (late / "manifest.json").write_text(json.dumps(manifest))
    anchors, costs = load_training_data(tmp_path, budget=25000)
    assert len(anchors) == 1 and costs["train_commands_charged"] == 17500
    assert costs["train_commands_available"] == 18304
    manifest.update(layout_hash="train", split="locked_test")
    (late / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate layout hash"):
        load_training_data(tmp_path)
