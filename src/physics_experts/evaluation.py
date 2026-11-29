"""Stage frozen native scenes, run one deployed policy and compare paired layout outcomes."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .layouts import fingerprint, load_layouts

METHODS = ("stock", "ordinary", "encoder_only", "physics")


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, allow_nan=False, indent=2)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def stage(layout_dir, native_dir, task):
    layouts = list(load_layouts(layout_dir))
    if not layouts or any(
        x.split not in ("locked_test", "transfer", "development", "calibration") for x in layouts
    ):
        raise ValueError("Evaluation requires a frozen evaluation split")
    native_dir.mkdir(parents=True, exist_ok=True)
    expected = {f"{task}_{i:06}.json" for i in range(len(layouts))}
    if any(p.name not in expected for p in native_dir.glob(f"{task}_*.json")):
        raise ValueError("Use a dedicated native seed directory for these research layouts")
    for index, layout in enumerate(layouts):
        path = native_dir / f"{task}_{index:06}.json"
        if path.exists():
            if fingerprint(json.loads(path.read_text(encoding="utf8"))) != layout.layout_hash:
                raise FileExistsError(f"Conflicting native scene: {path}")
        else:
            _save(path, layout.scene)
    return layouts


def _pose(env, label):
    position, rotation = env.scene_manager.layout_manager.get_instance_pose(
        0, label=label, relative=True
    )

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64).reshape(-1)

    xyz, quat = array(position), array(rotation)
    if xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(np.r_[xyz, quat]).all():
        raise ValueError(f"Missing physical pose for {label}")
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        raise ValueError(f"Invalid quaternion for {label}")
    w, x, y, z = quat / norm
    return xyz, np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def eval_one_episode(env, model_client):
    """Simulator-side hook. The native harness has already reset to its selected research scene."""
    output = Path(os.environ["BAGEL_PHYSICS_EVAL_DIR"])
    config = json.loads((output / "evaluation.json").read_text(encoding="utf8"))
    if env.num_envs != 1:
        raise ValueError("This cp1000 experiment requires one simulator environment")
    index = int(env.env_seeds[0])
    scene_file = Path(env.seed_manager.seed_info[index]["scene_layout"])
    scene_hash = fingerprint(json.loads(scene_file.read_text(encoding="utf8")))
    if scene_hash != config["layout_hashes"][index]:
        raise ValueError("Native scene does not match the frozen layout at this index")
    path = output / f"episode-{scene_hash}.json"
    if path.exists():
        raise FileExistsError(f"Duplicate evaluation of {scene_hash}; use a fresh run directory")
    client = {"_vpp2_client_id": f"physics-eval-{uuid4().hex}"}
    latency, attempted = [], 0
    initial_issued = int(env.take_action_cnt[0])
    record = {
        "layout_hash": scene_hash,
        "method": config["method"],
        "split": config["split"],
        "status": "failure",
        "native_success": False,
        "error": None,
    }
    try:
        info = model_client.call(func_name="physics_policy_info")
        if (info["method"], info["seed"], info["task"]) != (
            config["method"],
            config["policy_seed"],
            config["task"],
        ):
            record["status"] = "invalid_policy"
            raise ValueError(f"Loaded policy disagrees with the requested evaluation: {info}")
        model_client.call(func_name="reset")
        model_client.call(func_name="reset_client", obs=client)
        while not env.is_episode_end():
            started = perf_counter()
            model_client.call(func_name="update_obs", obs={**env.get_obs(), **client})
            actions = model_client.call(func_name="get_action", obs=client)
            latency.append((perf_counter() - started) * 1000)
            if len(actions) != 16:
                raise ValueError(f"Expected 16 controller commands, received {len(actions)}")
            for i, command in enumerate(actions):
                if env.is_episode_end():
                    break
                attempted += 1
                env.take_action(command)
                if i < 15 and not env.is_episode_end():
                    model_client.call(func_name="update_obs", obs={**env.get_obs(), **client})
        pos, angle = _pose(env, "t")
        goal, target_angle = _pose(env, "target_t")
        dtheta = float(np.arctan2(np.sin(angle - target_angle), np.cos(angle - target_angle)))
        xy = float(np.linalg.norm(pos[:2] - goal[:2]))
        record.update(
            status="complete",
            native_success=bool(env.success[0]),
            xy_m=xy,
            yaw_rad=dtheta,
            alignment=float(np.hypot(xy / 0.007, dtheta / np.deg2rad(7))),
        )
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record.update(
            executed_commands=int(env.take_action_cnt[0]) - initial_issued,
            attempted_commands=attempted,
            decision_ms=latency,
            replans=len(latency),
        )
        _save(path, record)


def report(runs):
    methods = {}
    training = {}
    ordered = None
    identities = set()
    for directory in runs:
        config = json.loads((directory / "evaluation.json").read_text(encoding="utf8"))
        hashes = config["layout_hashes"]
        key = config["method"]
        if key in methods or len(set(hashes)) != len(hashes) or not hashes:
            raise ValueError("Expected one run per method and unique evaluation layouts")
        identity = (config["split"], config["task"], config["policy_seed"])
        identities.add(identity)
        if len(identities) != 1 or (ordered is not None and set(ordered) != set(hashes)):
            raise ValueError("Pair methods on the identical split, task, seed and layouts")
        ordered = ordered or hashes
        rows = []
        for digest in ordered:
            row = json.loads((directory / f"episode-{digest}.json").read_text(encoding="utf8"))
            if row["layout_hash"] != digest or row["method"] != key:
                raise ValueError("Evaluation row identity mismatch")
            if row["status"] not in ("complete", "failure"):
                raise ValueError(f"Invalid evaluation for {digest}: {row['error']}")
            rows.append(row)
        methods[key] = rows
        training[key] = config.get("training", {})
    budgets = {
        (
            details.get("budget"),
            details.get("train_commands_charged"),
            details.get("train_cohort_sha256"),
            details.get("seed"),
        )
        for method, details in training.items()
        if method != "stock"
    }
    if len(budgets) > 1:
        raise ValueError(
            "Compare fine-tuning arms at the same budget, fit seed and training cohort"
        )
    summary = {}
    for key, rows in methods.items():
        wins = np.array([row["native_success"] for row in rows], dtype=float)
        times = [ms for row in rows for ms in row["decision_ms"]]
        aligned = [r["alignment"] for r in rows if r["status"] == "complete"]
        summary[key] = {
            "layouts": len(rows),
            "native_success": float(wins.mean()),
            "failures": sum(r["status"] != "complete" for r in rows),
            "training": training[key],
            "mean_alignment": float(np.mean(aligned)) if aligned else None,
            "executed_commands": sum(r["executed_commands"] for r in rows),
            "latency_p50_p95_ms": np.percentile(times, [50, 95]).tolist() if times else None,
        }
        for base in ("stock", "ordinary", "encoder_only"):
            if base not in methods or base == key:
                continue
            diff = wins - np.array([r["native_success"] for r in methods[base]], dtype=float)
            rng = np.random.default_rng(271828)
            boot = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
            summary[key][f"vs_{base}"] = {
                "gain": float(diff.mean()),
                "paired_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                "rescues": int((diff > 0).sum()),
                "broken_successes": int((diff < 0).sum()),
            }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="operation", required=True)
    run = tasks.add_parser("run", help="Stage layouts and launch native RoboDojo sim evaluation")
    run.add_argument("--layouts", required=True, type=Path)
    run.add_argument(
        "--native-layout-dir",
        required=True,
        type=Path,
        help="Dedicated Eval_Layout folder for the native evaluation seed",
    )
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--method", choices=METHODS, required=True)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--task", choices=["push_T", "push_T_random"], default="push_T")
    run.add_argument("--policy-seed", type=int, default=1)
    run.add_argument(
        "launcher", nargs=argparse.REMAINDER, help="-- followed by native sim launcher and args"
    )
    read = tasks.add_parser("report")
    read.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.operation == "report":
        print(json.dumps(report(args.runs), indent=2))
        return
    command = args.launcher[1:] if args.launcher[:1] == ["--"] else args.launcher
    if not command or (args.method == "stock") != (args.adapter is None):
        parser.error("Supply a native launch command and an adapter for every fine-tuned method")
    env = dict(
        os.environ,
        BAGEL_PHYSICS_EVAL_DIR=str(args.output.resolve()),
        BAGEL_PHYSICS_POLICY_SEED=str(args.policy_seed),
        EVAL_ENV_TYPE="sim",
    )
    env.pop("BAGEL_PHYSICS_CHECKPOINT", None)
    if env.get("PHYSICS_EXPERT_COLLECT_CONFIG"):
        parser.error("Disable collection for full-episode evaluation")
    layouts = stage(args.layouts, args.native_layout_dir, args.task)
    adapter_hash = None
    training = {}
    if args.adapter:
        import torch

        checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=True)
        if checkpoint["arm"] != args.method:
            raise ValueError("Requested method differs from the trained adapter")
        meta = checkpoint["metadata"]
        used = set(meta["train_layout_hashes"]) | set(meta.get("pilot_layout_hashes", []))
        if used & {x.layout_hash for x in layouts}:
            raise ValueError("Evaluation layouts overlap with training or pilot layouts")
        training = {key: meta[key] for key in ("seed", "budget", "train_commands_charged")}
        training["train_cohort_sha256"] = fingerprint(sorted(meta["train_layout_hashes"]))
        env["BAGEL_PHYSICS_CHECKPOINT"] = str(args.adapter.resolve())
        adapter_hash = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Evaluation output must be fresh: {args.output}")
    _save(
        args.output / "evaluation.json",
        {
            "schema_version": 1,
            "method": args.method,
            "adapter_sha256": adapter_hash,
            "task": args.task,
            "split": layouts[0].split,
            "policy_seed": args.policy_seed,
            "training": training,
            "layout_hashes": [x.layout_hash for x in layouts],
        },
    )
    subprocess.run(command, env=env, check=True)
    print(json.dumps(report([args.output]), indent=2))
