"""Compare the stock, disabled and zero-fusion cp1000 adapters in isolated processes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

BAGEL_REV = "5ee336773d06019ff3d260ac4a9124f69d7dd7f7"
COMMAND_KEYS = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")


def observation(tick):
    row, col = np.indices((240, 320))
    image = np.stack((col + tick, row - tick, 3 * row + col + tick), axis=-1).astype(np.uint8)
    state = {}
    for side, sign in (("left", -1), ("right", 1)):
        state[f"{side}_ee_pose"] = np.asarray([0.1 * sign, -0.15, 0.2, 1, 0, 0, 0], np.float32)
        state[f"{side}_ee_joint_state"] = np.array([0.5], np.float32)
    vision = {
        key: {"color": np.roll(image, 17 * i, axis=1)}
        for i, key in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist"))
    }
    return {
        "state": state,
        "vision": vision,
        "env_idx": 0,
        "_vpp2_client_id": "parity",
        "task_instruction": "Push the T-shaped block to align it precisely with the gray T-shaped pad.",
    }


def trajectory_trace(model):
    model.reset()
    model.reset_client({"_vpp2_client_id": "parity"})
    trace = {}
    for tick in range(17):
        obs = observation(tick)
        model.update_obs(obs)
        if tick not in (0, 16):
            continue
        actions = model.get_action(obs)
        ensemble = model._last_ensemble
        if ensemble["overlap"] != (tick == 16):
            raise ValueError(f"Invalid ensemble overlap at tick {tick}")
        trace[f"{tick}_chunk"] = ensemble["new_chunk"].copy()
        trace[f"{tick}_previous"] = model._ensemble_by_virtual[0].previous.copy()
        trace[f"{tick}_old_aligned"] = (
            np.empty((0, 16), np.float32) if tick == 0 else ensemble["old_aligned"].copy()
        )
        trace[f"{tick}_prefix"] = ensemble["output"].copy()
        trace[f"{tick}_commands"] = np.stack(
            [np.concatenate([action[k] for k in COMMAND_KEYS]) for action in actions]
        )
        for kind in ("chunk", "prefix", "commands"):
            array = trace[f"{tick}_{kind}"]
            if array.shape != (32 if kind == "chunk" else 16, 16) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {kind} at tick {tick}")
    if model.history_guard_mismatches or model.history_guard_duplicates:
        raise ValueError("Observation history diverged")
    return trace


def compare(reference, actual):
    if set(reference) != set(actual):
        raise ValueError("Parity traces contain different fields")
    for key, expected in reference.items():
        other = actual[key]
        if (
            expected.dtype != other.dtype
            or expected.shape != other.shape
            or expected.tobytes() != other.tobytes()
        ):
            raise ValueError(f"Byte parity failed for {key}")


def _worker(args):
    # Import explicitly from the requested worktree, even with an editable policy installed.
    sys.path.insert(0, str(args.source.resolve() / "src"))
    from bagel_robotics.inference import robodojo
    from bagel_robotics.inference.checkpoint_compat import COMPATIBILITY

    src = args.source.resolve() / "src"
    if not Path(robodojo.__file__).resolve().is_relative_to(src):
        raise RuntimeError("Wrong Bagel source loaded")
    for names in COMPATIBILITY["environment_aliases"].values():
        for name in names:
            os.environ.pop(name, None)
    cfg = {
        "seed": 1,
        "device": "cuda",
        "bundle_path": str(args.bundle.resolve()),
        "wan_model_dir": str(args.wan_root.resolve()),
    }
    model = robodojo.Model(cfg)
    adapter = None
    if args.mode == "zero":
        from physics_experts.model import PhysicsAdapter

        expert = model.model.model.action_expert
        adapter = PhysicsAdapter(expert.head.in_features).to(expert.head.weight.device).eval()
        adapter.install_action_head(expert)
        model.model.physics_adapter = adapter
    encoder_calls = []
    if adapter is not None:
        adapter.encoder.register_forward_hook(lambda *unused: encoder_calls.append(1))
    with patch.object(
        model.model, "_infer_action_chunk", wraps=model.model._infer_action_chunk
    ) as draws:
        trace = trajectory_trace(model)
    if draws.call_count != 2 or len(encoder_calls) != (2 if adapter is not None else 0):
        raise ValueError("Expected one action draw (and one enabled physics encode) per replan")
    np.savez(args.archive, **trace)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stock", type=Path, help="Clean checkout of pinned Bagel source")
    p.add_argument("--integrated", type=Path, default=Path("vendor/bagel"))
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--wan-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=["stock", "disabled", "zero"], help=argparse.SUPPRESS)
    p.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--archive", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.mode:
        _worker(args)
        return
    if args.stock is None:
        p.error("--stock is required")
    git = ["git", "-C", str(args.stock.resolve())]
    rev = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if rev != BAGEL_REV or subprocess.check_output([*git, "status", "--porcelain", "--", "src"]):
        raise ValueError("Stock source must be the unmodified pinned Bagel checkout")
    env = dict(os.environ, PYTHONHASHSEED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for name in ("BAGEL_PHYSICS_CHECKPOINT", "BAGEL_PHYSICS_ANCHOR_DIR"):
        env.pop(name, None)
    report = {"passed": False, "bagel_source": rev, "replans": [0, 16], "matches": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        reference = {}
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("stock", "disabled", "zero"):
                archive = Path(tmp) / f"{mode}.npz"
                source = args.stock if mode == "stock" else args.integrated
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "physics_experts",
                        "parity",
                        "--mode",
                        mode,
                        "--source",
                        str(source),
                        "--archive",
                        str(archive),
                        "--bundle",
                        str(args.bundle),
                        "--wan-root",
                        str(args.wan_root),
                        "--output",
                        str(args.output),
                    ],
                    env=env,
                    check=True,
                )
                with np.load(archive, allow_pickle=False) as data:
                    trace = dict(data)
                if mode == "stock":
                    reference = trace
                else:
                    compare(reference, trace)
                report["matches"][mode] = {
                    k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in trace.items()
                }
        report["passed"] = True
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Byte parity passed on replans 1 and 2. Report: {args.output}")
