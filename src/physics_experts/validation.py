"""Validate physical units, trace lengths and cross-file identities for a replay run."""

import argparse
import json
from importlib import resources
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator


def _validator(name):
    schema = resources.files("physics_experts").joinpath("schemas", f"{name}.schema.json")
    return Draft202012Validator(json.loads(schema.read_text(encoding="utf8")))


def _artifact(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact path escapes its layout: {name}")
    return path


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_run(directory):
    from .pilot import edit

    manifests = sorted(Path(directory).glob("layout-*/manifest.json"))
    _check(manifests, "No layout attempt manifests found")
    manifest_validator, branch_validator = _validator("manifest"), _validator("branch_record")
    layout_hashes, split_ids = set(), set()
    branches = commands = 0
    for path in manifests:
        m = json.loads(path.read_text(encoding="utf8"))
        manifest_validator.validate(m)
        digest, identifier = m["layout_hash"], (m["split"], m["layout_id"])
        _check(
            digest not in layout_hashes and identifier not in split_ids,
            f"Duplicate layout in {path}",
        )
        _check(path.parent.name == f"layout-{digest}", f"Layout hash mismatch in {path}")
        layout_hashes.add(digest)
        split_ids.add(identifier)
        prefix = None
        if m.get("anchor_archive"):
            with np.load(_artifact(path.parent, m["anchor_archive"]), allow_pickle=False) as anchor:
                prefix = anchor["nominal_prefix"]
                _check(prefix.shape == (16, 16) and np.isfinite(prefix).all(), "Invalid prefix")
                _check(anchor["raw_chunk"].shape == (32, 16), "Invalid raw proposal")
                _check(
                    anchor["rgb"].shape == (4, 3, 3, 64, 96)
                    and anchor["rgb"].dtype == np.uint8
                    and anchor["rgb_valid"].shape == (4,),
                    "Invalid causal RGB history",
                )
                _check(
                    anchor["previous_raw_chunk"].shape
                    == ((32, 16) if anchor["has_previous"].item() else (0, 16)),
                    "Invalid previous raw proposal",
                )
        names, issued = set(), 0
        ledger = path.parent / "branches.jsonl"
        for line in ledger.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            branch_validator.validate(row)
            name, count = row["name"], row["executed_count"]
            _check(
                name not in names
                and row["layout_hash"] == digest
                and row["anchor_id"] == m["anchor_id"],
                f"Inconsistent branch {name}",
            )
            names.add(name)
            issued += count
            if row["archive"]:
                with np.load(_artifact(path.parent, row["archive"]), allow_pickle=False) as data:
                    cmd = data["commands"]
                    _check(
                        cmd.shape == (count, 16) and np.isfinite(cmd).all(),
                        f"Wrong command trace length for {name}",
                    )
                    _check(
                        data["executed_count"].item() == count, "Archive count differs from ledger"
                    )
                    if prefix is not None:
                        expected = edit(prefix, row["coefficients"])[:count]
                        _check(
                            np.array_equal(cmd, expected),
                            f"Command differs from requested edit: {name}",
                        )
                    if row["valid"]:
                        _check(
                            data["ik_ok"].shape == (count, 2) and data["ik_ok"].all(),
                            "Missing or failed IK marked valid",
                        )
                        _check(np.isfinite(data["effect"]).all(), "Missing measured outcome")
            else:
                _check(count == 0, "Issued commands require an archive")
        _check(issued == m["counts"]["branch_commands"], f"Incorrect accounting for {digest}")
        branches += len(names)
        commands += sum(
            m["counts"][k] for k in ("approach_commands", "replay_commands", "branch_commands")
        )
    return {"layout_attempts": len(manifests), "branches": branches, "executed_commands": commands}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(validate_run(args.directory), indent=2))
