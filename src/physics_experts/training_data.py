"""Read replayed simulator evidence for corrective imitation and effect learning."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pilot import CHANNELS, SCALE, difference, error

EFFECT_SCALE = SCALE.astype(np.float32)
XY = list(CHANNELS)


def checked(value, shape, name):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid {name}, expected finite {shape}")
    return result


def raw_winning_target(raw, nominal, issued, has_previous):
    """Invert only the measured planar edit in the released 90/10 ensemble."""
    raw = checked(raw, (32, 16), "raw chunk")
    nominal = checked(nominal, (16, 16), "nominal executable prefix")
    issued = checked(issued, (16, 16), "winning command prefix")
    delta = issued - nominal
    if np.any(np.delete(delta, XY, axis=1) != 0):
        raise ValueError("Only post-ensemble XY edits are invertible by this training protocol")
    if np.max(np.abs(delta[:, XY])) > 0.00401:
        raise ValueError("Winning command exceeds the configured 4 mm intervention")
    result = raw.copy()
    result[:16, XY] += delta[:, XY] / (0.9 if has_previous else 1.0)
    return result


@dataclass
class Branch:
    name: str
    commands: np.ndarray
    effect: np.ndarray
    start: np.ndarray
    end: np.ndarray
    lift: bool
    contact_mode: object

    def error(self, goal):
        return error(self.end, goal)


@dataclass
class TrainingAnchor:
    layout_hash: str
    path: Path
    branches: list
    pairs: list
    pair_contact_counts: dict
    state: np.ndarray
    winning_target: np.ndarray | None


def read_branches(directory):
    ledger = directory / "branches.jsonl"
    branches = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if not item.get("valid") or not item.get("archive") or item["executed_count"] != 16:
            continue
        archive = (directory / item["archive"]).resolve()
        if not archive.is_relative_to(directory.resolve()):
            raise ValueError("Branch archive escapes its layout directory")
        with np.load(archive, allow_pickle=False) as data:
            commands = np.asarray(data["commands"])
            if commands.shape != (16, 16):
                continue
            name = item["name"]
            if name in branches:
                raise ValueError(f"Duplicate branch name: {name}")
            measured = checked(data["effect"], (3,), "effect")
            start = checked(data["start_pose"], (3,), "start pose")
            end = checked(data["end_pose"], (3,), "end pose")
            if not np.allclose(difference(measured, difference(end, start)), 0, atol=1e-6):
                raise ValueError(f"Effect label does not match measured block poses in {archive}")
            branches[name] = Branch(
                name,
                checked(commands, (16, 16), name),
                measured,
                start,
                end,
                bool(item["lift"]),
                item.get("contact_mode"),
            )
    return branches


def read_training_anchor(directory, manifest):
    branches = read_branches(directory)
    if not branches:
        return None
    path = directory / "anchor.npz"
    ordered = list(branches.values())
    indices = {entry.name: index for index, entry in enumerate(ordered)}
    pairs = []
    contact_counts = {"unknown": 0, "matched": 0, "different": 0}
    for name, index in indices.items():
        if name.startswith("probe_") and name.endswith("_plus"):
            peer = name.removesuffix("_plus") + "_minus"
            if peer in indices:
                # These are differences between two *finite executions*. Unknown or switched
                # contact still supplies a valid observed difference, never a Jacobian label.
                modes = [branches[name].contact_mode, branches[peer].contact_mode]
                unknown = any(
                    mode is None
                    or mode == "unknown"
                    or (isinstance(mode, list) and any(t in (None, "unknown") for t in mode))
                    for mode in modes
                )
                classification = (
                    "unknown" if unknown else ("matched" if modes[0] == modes[1] else "different")
                )
                contact_counts[classification] += 1
                pairs.append((index, indices[peer]))
    with np.load(path, allow_pickle=False) as data:
        state = checked(data["state"], (16,), "state")
        goal = checked(data["goal"], (3,), "goal")
        target = None
        winner = manifest.get("winner_source")
        if manifest["winner_confirmed"] and all(
            name in branches for name in ("nominal_a", "nominal_b", "confirmed_winner", winner)
        ):
            a, b = branches["nominal_a"].error(goal), branches["nominal_b"].error(goal)
            repeat = branches["confirmed_winner"]
            source = branches[winner]
            floor = abs(a - b)
            reliable = (a + b) / 2 - max(repeat.error(goal), source.error(goal)) > floor
            if (
                reliable
                and not source.lift
                and not repeat.lift
                and np.array_equal(source.commands, repeat.commands)
            ):
                target = raw_winning_target(
                    data["raw_chunk"],
                    data["nominal_prefix"],
                    source.commands,
                    bool(data["has_previous"].item()),
                )
                from bagel_robotics.inference.temporal_ensemble import TemporalEnsemble

                ensemble = TemporalEnsemble()
                previous = data["previous_raw_chunk"] if data["has_previous"].item() else None
                if previous is not None:
                    ensemble.apply(checked(previous, (32, 16), "previous raw chunk"))
                if not np.array_equal(ensemble.apply(data["raw_chunk"]), data["nominal_prefix"]):
                    raise ValueError("Stock ensemble does not reproduce the logged nominal prefix")
                ensemble.previous = previous
                if not np.allclose(ensemble.apply(target), source.commands, rtol=0, atol=2e-7):
                    raise ValueError("Corrected raw target does not reproduce issued commands")
    return TrainingAnchor(
        manifest["layout_hash"], path, ordered, pairs, contact_counts, state, target
    )


def load_training_data(run_directory, *, budget=None):
    """Use an ordered prefix of paid training layouts, charging failed attempts as well."""
    seen = set()
    anchors = []
    train = []
    charged = 0
    counts = {
        "train_commands_available": 0,
        "train_commands_charged": 0,
        "train_layouts_attempted": 0,
    }
    if budget not in (None, 25000, 100000, 400000):
        raise ValueError("Expected a prespecified 25k, 100k or 400k total budget")
    train_cap = int(budget * 0.7) if budget is not None else None
    for path in sorted(Path(run_directory).glob("layout-*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        layout_hash, split = manifest["layout_hash"], manifest["split"]
        if layout_hash in seen:
            raise ValueError(f"Duplicate layout hash {layout_hash}")
        seen.add(layout_hash)
        if split != "train":
            continue
        costs = manifest["counts"]
        fields = [costs[k] for k in ("approach_commands", "replay_commands", "branch_commands")]
        if any(type(value) is not int or value < 0 for value in fields):
            raise ValueError(f"Invalid controller-command accounting at {path}")
        cost = sum(fields)
        counts["train_commands_available"] += cost
        train.append((manifest["layout_id"], path, manifest, cost))
    for _, path, manifest, cost in sorted(train, key=lambda record: record[0]):
        if train_cap is not None and charged >= train_cap:
            break
        charged += cost
        counts["train_layouts_attempted"] += 1
        if train_cap is not None and charged > train_cap:
            # This layout would still be incomplete at the cap. Never borrow its later labels.
            charged = train_cap
            break
        if manifest["status"] != "complete" or not manifest["repeat_valid"]:
            continue
        anchor = read_training_anchor(path.parent, manifest)
        if anchor is not None:
            anchors.append(anchor)
    if not any(anchor.winning_target is not None for anchor in anchors):
        raise ValueError(
            "The train split needs a winner confirmed on a fresh replay above the A/A noise floor"
        )
    counts["train_commands_charged"] = charged
    return anchors, counts
