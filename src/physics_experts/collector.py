"""Collect paired cp1000 replays in a running single-env RoboDojo evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .layouts import GEOMETRY, instances, load_layouts, rotation
from .pilot import difference, edit, error, permuted, probe_name, quat_angle, solve


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def near_contact(sample, prefix, scene, geometry):
    block, _ = instances(scene)
    if np.linalg.norm(sample["goal"][:2] - sample["block"][:2]) < 0.007 and quat_angle(
        sample["goal_quat"], sample["quat"]
    ) < np.deg2rad(7):
        return False
    scale = np.asarray(block["scale"])
    pose = sample["block"]
    for offset in (0, 8):
        local = (prefix[:, offset : offset + 2] - pose[:2]) @ rotation(pose[2])
        height = np.abs(prefix[:, offset + 2] - (sample["z"] + geometry["top_z"] * scale[2]))
        for rect in geometry["t"]:
            low, high = np.asarray(rect[:2]) * scale[:2], np.asarray(rect[2:]) * scale[:2]
            dist = np.linalg.norm(np.maximum(np.maximum(low - local, local - high), 0.0), axis=1)
            if np.any((dist <= 0.015) & (height <= 0.020)):
                return True
    return False


def matches(reference, current):
    return np.linalg.norm(reference["block"][:2] - current["block"][:2]) <= 0.001 and quat_angle(
        reference["quat"], current["quat"]
    ) <= np.deg2rad(1.0)


@contextmanager
def charged(runtime, counts, kind):
    issued, ticks, failures = runtime.issued, runtime.ticks, runtime.ik_failures
    try:
        yield
    finally:
        counts[kind] += runtime.issued - issued
        counts["physics_ticks"] += runtime.ticks - ticks
        counts["ik_failures"] += runtime.ik_failures - failures


def collect_layout(runtime, layout, output, geometry=GEOMETRY, *, phase="all"):
    directory = Path(output) / f"layout-{layout.layout_hash}"
    continuing = phase == "finish_screened"
    directory.mkdir(parents=True, exist_ok=continuing)
    counts = {
        "resets": 0,
        "approach_commands": 0,
        "replay_commands": 0,
        "branch_commands": 0,
        "physics_ticks": 0,
        "ik_failures": 0,
        "policy_replans": 0,
        "failed_branches": 0,
    }
    manifest = {
        "schema_version": 2,
        "layout_hash": layout.layout_hash,
        "layout_id": layout.layout_id,
        "split": layout.split,
        "anchor_id": None,
        "status": "collecting",
        "command_index": None,
        "winner_source": None,
        "winner_confirmed": False,
        "repeat_valid": False,
        "anchor_archive": None,
        "counts": counts,
    }
    if continuing:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        if manifest.get("phase") != "screened" or not manifest["repeat_valid"]:
            raise ValueError("Only a committed, valid repeat screen can resume")
        counts = manifest["counts"]
    manifest["phase"] = "probing" if continuing else "screening"
    write_json(directory / "manifest.json", manifest)
    branch_log = directory / "branches.jsonl"
    branch_log.touch()
    history, history_ik = [], []
    recent = deque(maxlen=4)

    def reset():
        counts["resets"] += 1
        with charged(runtime, counts, "replay_commands"):
            runtime.reset(layout)

    def approach():
        reset()
        while not runtime.done():
            sample = runtime.observe()
            counts["policy_replans"] += 1
            proposal = runtime.proposal()
            prefix = np.asarray(proposal["prefix"], np.float32)
            if prefix.shape != (16, 16) or not np.isfinite(prefix).all():
                raise ValueError("Invalid native executable prefix")
            for i, command in enumerate(prefix):
                if runtime.done():
                    return None
                if i:
                    sample = runtime.observe()
                previous = history[-1] if history else sample["state"]
                x, y, theta = sample["block"]
                recent.append(
                    np.r_[sample["state"], previous, x, y, np.sin(theta), np.cos(theta), 1.0]
                )
                if i == 0 and near_contact(sample, prefix, layout.scene, geometry):
                    return sample, prefix, proposal
                history.append(command.copy())
                with charged(runtime, counts, "approach_commands"):
                    ok, _ = runtime.execute(command)
                history_ik.append(ok.copy())
        return None

    def branch(name, role, coefficients):
        coefficients = np.asarray(coefficients, float)
        row = {
            "schema_version": 2,
            "layout_hash": layout.layout_hash,
            "anchor_id": manifest["anchor_id"],
            "name": name,
            "role": role,
            "coefficients": coefficients.tolist(),
            "valid": False,
            "status": "failure",
            "archive": None,
            "executed_count": 0,
            "error": None,
            "lift": False,
            "native_terminal": False,
            "native_success": False,
            "termination_reason": None,
            "start_pose": None,
            "end_pose": None,
            "contact_mode": None,
        }
        commands, results, reached, joints, offsets = [], [], [], [], [0]
        start = end = None
        branch_issued = None
        proposed = edit(prefix, coefficients)
        try:
            reset()
            with charged(runtime, counts, "replay_commands"):
                for idx, cmd in enumerate(history):
                    if runtime.done():
                        raise ValueError("Terminal state while replaying approach")
                    runtime.observe()
                    ok, _ = runtime.execute(cmd)
                    if not np.array_equal(history_ik[idx], ok):
                        row["status"] = "replay_mismatch"
                        raise ValueError("Replayed approach changed IK statuses")
            if runtime.done():
                row["status"] = "replay_mismatch"
                raise ValueError("Replay ended before the anchor")
            start = runtime.observe()
            end = start
            row["start_pose"] = start["block"].tolist()
            if (
                not matches(anchor, start)
                or np.max(
                    np.abs(
                        start["state"][[0, 1, 2, 8, 9, 10]] - anchor["state"][[0, 1, 2, 8, 9, 10]]
                    )
                )
                > 0.001
                or any(
                    quat_angle(start["state"][j : j + 4], anchor["state"][j : j + 4])
                    > np.deg2rad(1)
                    for j in (3, 11)
                )
            ):
                row["status"] = "replay_mismatch"
                raise ValueError("Replay did not reproduce pre-action block and wrist pose")
            branch_issued = runtime.issued
            with charged(runtime, counts, "branch_commands"):
                for i, cmd in enumerate(proposed):
                    if runtime.done():
                        break
                    if i:
                        runtime.observe()
                    before = runtime.issued
                    try:
                        ok, actual = runtime.execute(cmd)
                    finally:
                        if runtime.issued > before:
                            commands.append(cmd)
                            joints.extend(getattr(runtime, "joint_targets", []))
                            offsets.append(len(joints))
                    results.append(ok)
                    reached.append(actual)
                    end = runtime.measure()
            row["native_terminal"] = runtime.done()
            row["native_success"] = bool(row["native_terminal"] and runtime.native_success())
            if row["native_terminal"]:
                row["termination_reason"] = runtime.termination_reason()
            row["status"] = "terminal" if row["native_terminal"] else "complete"
            row["valid"] = bool(
                commands
                and np.all(results)
                and row["termination_reason"] != "unstable_simulation"
                and (
                    len(commands) == 16 or row["termination_reason"] in {"success", "task_failure"}
                )
            )
            if not row["valid"]:
                row.update(status="failure", error="IK failure or incomplete execution")
        except Exception as exc:  # noqa: BLE001 - record simulator, transport and control failures per attempt
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            row["executed_count"] = 0 if branch_issued is None else runtime.issued - branch_issued
            row["lift"] = bool(runtime.lift) if start is not None else False
            if end is not None:
                row["end_pose"] = end["block"].tolist()
                row["end_quat"] = end["quat"].tolist()
                row["endpoint_error"] = error(end["block"], anchor["goal"])

            def pose7(sample):
                if sample is None:
                    return np.full(7, np.nan)
                return np.r_[sample["block"][:2], sample["z"], sample["quat"]]

            archive = f"branch-{name}.npz"
            completed = len(results)
            while len(results) < len(commands):
                results.append([False, False])
                reached.append(np.full((2, 7), np.nan))
            np.savez_compressed(
                directory / archive,
                commands=np.array(commands).reshape(-1, 16),
                requested_prefix=proposed,
                coefficients=coefficients,
                ik_ok=np.array(results, bool).reshape(-1, 2),
                reached_wrist=np.array(reached).reshape(-1, 2, 7),
                completed_commands=np.arange(len(commands)) < completed,
                joint_targets=np.asarray(joints, dtype=np.float32),
                joint_target_offsets=np.asarray(offsets, dtype=np.int32),
                start_pose7=pose7(start),
                end_pose7=pose7(end),
                executed_count=row["executed_count"],
                start_pose=row["start_pose"] if start is not None else np.full(3, np.nan),
                end_pose=row["end_pose"] if end is not None else np.full(3, np.nan),
                effect=difference(end["block"], start["block"])
                if end is not None
                else np.full(3, np.nan),
            )
            row["archive"] = archive
            with branch_log.open("a", encoding="utf8") as fh:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
            counts["failed_branches"] += int(not row["valid"])
            write_json(directory / "manifest.json", manifest)
        return row

    def screen():
        nonlocal anchor, prefix
        found = approach()
        if found is None:
            manifest["status"] = "no_anchor"
            return {}
        anchor, prefix, proposal = found
        manifest.update(
            anchor_id=f"{layout.layout_hash}:{len(history)}", command_index=len(history)
        )
        previous = proposal["previous_raw_chunk"]
        archive = {
            k: np.asarray(proposal[k])
            for k in (
                "rgb",
                "rgb_valid",
                "cp_image",
                "cp_history",
                "state",
                "instruction",
                "action_seed",
                "video_seed",
                "raw_chunk",
            )
        }
        padded = list(recent)
        while len(padded) < 4:
            copy = padded[0].copy()
            copy[-1] = 0.0
            padded.insert(0, copy)
        np.savez_compressed(
            directory / "anchor.npz",
            **archive,
            nominal_prefix=prefix,
            has_previous=previous is not None,
            previous_raw_chunk=np.empty((0, 16), np.float32) if previous is None else previous,
            goal=anchor["goal"],
            object_start=anchor["block"],
            history=np.float32(padded),
            history_valid=np.asarray(padded)[:, -1].astype(bool),
            previous_command_valid=np.arange(len(history) - 3, len(history) + 1) > 0,
            block_quat=anchor["quat"],
            goal_quat=anchor["goal_quat"],
            block_z=anchor["z"],
            approach_commands=np.asarray(history, np.float32).reshape(-1, 16),
            approach_ik=np.array(history_ik, bool).reshape(-1, 2),
        )
        manifest["anchor_archive"] = "anchor.npz"
        rows = {}
        for name in ("nominal_a", "nominal_b"):
            rows[name] = branch(name, "nominal", np.zeros(4))
        a, b = rows["nominal_a"], rows["nominal_b"]
        if a["valid"] and b["valid"]:
            with (
                np.load(directory / a["archive"]) as first,
                np.load(directory / b["archive"]) as second,
            ):
                manifest["repeat_valid"] = bool(
                    np.linalg.norm(difference(a["end_pose"], b["end_pose"])[:2]) <= 0.001
                    and quat_angle(a["end_quat"], b["end_quat"]) <= np.deg2rad(1.0)
                    and np.array_equal(first["ik_ok"], second["ik_ok"])
                    and a["native_terminal"] == b["native_terminal"]
                    and a["termination_reason"] == b["termination_reason"]
                    and a["native_success"] == b["native_success"]
                    and a["lift"] == b["lift"]
                )
        if not manifest["repeat_valid"]:
            manifest["status"] = "invalid_repeat"
        return rows

    anchor = prefix = None
    try:
        if continuing:
            with np.load(directory / "anchor.npz", allow_pickle=False) as data:
                anchor = {
                    "block": data["object_start"],
                    "goal": data["goal"],
                    "quat": data["block_quat"],
                    "goal_quat": data["goal_quat"],
                    "state": data["history"][-1, :16],
                    "z": float(data["block_z"]),
                }
                prefix = data["nominal_prefix"]
                history = data["approach_commands"]
                history_ik = data["approach_ik"]
            rows = {r["name"]: r for r in map(json.loads, branch_log.read_text().splitlines())}
            if set(rows) != {"nominal_a", "nominal_b"}:
                raise ValueError("Inconsistent screened branch ledger")
        else:
            rows = screen()
        if not manifest["repeat_valid"]:
            return manifest
        if phase == "screen":
            manifest["phase"] = "screened"
            return manifest
        a, b = rows["nominal_a"], rows["nominal_b"]
        for radius in (4, 2):
            for axis in range(4):
                for sign in (1, -1):
                    name = probe_name(radius, axis, sign)
                    rows[name] = branch(name, "probe", np.eye(4)[axis] * sign * radius / 4)
        valid = [r for r in rows.values() if r["valid"] and r["name"].startswith("probe_4mm_")]
        if not valid:
            manifest.update(status="failed", error="No valid four-millimetre probe")
            return manifest
        best = min(valid, key=lambda r: r["endpoint_error"])
        manifest["winner_source"] = best["name"]
        confirmed = branch("confirmed_winner", "confirmed_winner", best["coefficients"])
        baseline = 0.5 * (a["endpoint_error"] + b["endpoint_error"])
        noise = abs(a["endpoint_error"] - b["endpoint_error"])
        manifest["winner_confirmed"] = bool(
            confirmed["valid"]
            and not confirmed["lift"]
            and baseline - confirmed["endpoint_error"] > noise
        )
        if not all(rows[probe_name(4, j, s)]["valid"] for j in range(4) for s in (1, -1)):
            manifest.update(status="failed", error="Incomplete four-millimetre secants")
            return manifest
        c = solve(rows, anchor["goal"])
        opt = branch("optimized", "optimized", c)
        random = branch("random_control", "random_control", permuted(c, layout.layout_id))
        manifest["new_lift_violation"] = bool(opt["lift"] and not (a["lift"] or b["lift"]))
        if opt["valid"] and random["valid"]:
            gain = baseline - opt["endpoint_error"]
            manifest["oracle"] = {
                "win": bool(gain > noise),
                "relative_gain": gain / max(baseline, 1e-12),
                "random_contrast": random["endpoint_error"] - opt["endpoint_error"],
                "nominal_error": baseline,
                "repeat_noise": noise,
            }
        manifest["status"] = "complete" if counts["failed_branches"] == 0 else "failed"
    except Exception as exc:  # noqa: BLE001 - failed layouts remain in the prespecified denominator
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        write_json(directory / "manifest.json", manifest)
    return manifest


def run_collection(runtime, config):
    pool, out = Path(config["layouts"]), Path(config["output"])
    manifest_bytes = (pool / "manifest.json").read_bytes()
    geometry = json.loads(manifest_bytes)["geometry"]
    out.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "schema_version": 2,
        "split": config["split"],
        "horizon": 32,
        "executed_prefix": 16,
        "layout_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "basis": {"columns": [0, 1, 8, 9], "radii_mm": [4, 2], "profile": "peak-normalized sin^2"},
        "bagel_code_revision": "5ee336773d06019ff3d260ac4a9124f69d7dd7f7",
        "model_revision": "399fa70b50987a2e7287e1fccf5294406aa4a647",
        "runtime": runtime.provenance(),
    }
    run_path = out / "run_manifest.json"
    if run_path.is_file():
        if json.loads(run_path.read_text(encoding="utf8")) != run_metadata:
            raise ValueError("Existing run uses different layouts or policy/controller provenance")
    else:
        with run_path.open("x", encoding="utf8") as fh:
            json.dump(run_metadata, fh, indent=2, allow_nan=False)
    records = []
    layouts = list(load_layouts(pool))
    screening = config["split"] == "pilot"
    for layout in layouts:
        if layout.split != config["split"]:
            raise ValueError("Input layout pool and requested split differ")
        previous = out / f"layout-{layout.layout_hash}" / "manifest.json"
        if previous.is_file():
            record = json.loads(previous.read_text(encoding="utf8"))
            if record["status"] == "collecting" and record.get("phase") != "screened":
                raise RuntimeError(
                    f"Interrupted collection at {previous}; preserve its ledger before retry"
                )
        else:
            record = collect_layout(
                runtime, layout, out, geometry, phase="screen" if screening else "all"
            )
        records.append(record)
    attempts = [r for r in records if r["anchor_id"] is not None]
    screen_pass = attempts and sum(not r["repeat_valid"] for r in attempts) / len(attempts) <= 0.10
    for idx, (layout, record) in enumerate(zip(layouts, records)):
        if record["status"] != "collecting" or record.get("phase") != "screened":
            continue
        if screen_pass:
            records[idx] = collect_layout(runtime, layout, out, geometry, phase="finish_screened")
        else:
            record.update(status="failed", error="Pilot cohort failed nominal-repeat agreement")
            write_json(out / f"layout-{layout.layout_hash}" / "manifest.json", record)
    return [r["status"] for r in records]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare native simulator collection configuration."
    )
    parser.add_argument("--layouts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    pool = list(load_layouts(args.layouts))
    if not pool or any(item.split != args.split for item in pool):
        parser.error("Layout pool is empty or belongs to another split")
    args.config.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.config,
        {
            "layouts": str(args.layouts.resolve()),
            "output": str(args.output.resolve()),
            "split": args.split,
        },
    )
    print(
        f"Set PHYSICS_EXPERT_COLLECT_CONFIG={args.config.resolve()} in the native "
        "Bagel RoboDojo simulator process and launch one non-batch push_T evaluation episode."
    )


if __name__ == "__main__":
    main()
