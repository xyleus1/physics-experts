"""Generate immutable, replayable push_T research scenes from a native layout."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The plan-view union of rectangles in metres, from the unscaled USD meshes:
# HF RoboDojo-Benchmark/RoboDojo at 1127bda94f172d757386945af3eb3a6754d1a4e6,
# Assets/Object/RoboDojo/{Rigid/t,Geometry/t_cushion}/00000/object.usdz.
# SHA-256: 98bae9ae3dddf67e58004695930c09f3d36f715dfa2bf5d65d1ed2b7179fa493
# and 4823fa3cfaf1a41cd26dd29deca0f5549da20f1211284d5d944618701a2115bf.
# Rigid/t/00001 (push_T_random) has the same mesh footprint and top face,
# SHA-256 f6634d82aa7e5a389b17f8ce40af445a82e156a02c1c45d08c64838b6c41b7c2.
GEOMETRY = {
    "t": [[-0.040, -0.030, -0.020, 0.030], [-0.020, -0.010, 0.040, 0.010]],
    "target_t": [[-0.042, -0.034, -0.022, 0.034], [-0.022, -0.010, 0.042, 0.010]],
    "top_z": 0.0075,
}
SPLITS = {
    "pilot": (24, 104729),
    "train": (None, 130363),
    "development": (128, 155921),
    "calibration": (128, 181081),
    "locked_test": (200, 206369),
    "transfer": (200, 231701),
}
REFERENCE_TEMPLATES = {
    "27b8d1d87a3d74f117cea5efd6ff320957efb1a2d37ce78cda638f81c3a2b23a": "push_T_0.json",
    "5a6193014c9a067070f30568576265f19950e3fffd0f1a0a891712891f1b475f": "push_T_random_0.json",
}


@dataclass(frozen=True)
class ResearchLayout:
    layout_id: int
    layout_hash: str
    split: str
    scene: dict


def fingerprint(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def instances(scene):
    return (
        next(x for x in scene["Rigid"]["t"] if x["label"] == "t"),
        next(x for x in scene["Geometry"]["t_cushion"] if x["label"] == "target_t"),
    )


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def polygons(rectangles, scale, pose):
    shapes = []
    for x0, y0, x1, y1 in rectangles:
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        shapes.append((corners * scale[:2]) @ rotation(pose[2]).T + pose[:2])
    return shapes


def intersect(a, b):
    for polygon in (a, b):
        for edge in (polygon[1] - polygon[0], polygon[2] - polygon[1]):
            axis = [-edge[1], edge[0]]
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def generate_layouts(template, output, *, split, count, seed, geometry=GEOMETRY):
    """Draw block then goal poses. Retain the native asset, height and table."""
    if count < 1 or int(seed) < 0:
        raise ValueError("count must be positive and seed nonnegative")
    block, pad = instances(template)
    if geometry == GEOMETRY and (block["category_idx"] not in (0, 1) or pad["category_idx"] != 0):
        raise ValueError("Supply geometry for these non-reference asset IDs")
    table = template["Table"]
    if not np.allclose(np.abs(table["default_ori"]), [1, 0, 0, 0]):
        raise ValueError("Research pose sampling requires a world-aligned table")
    center, half = np.array(table["default_pos"])[:2], np.array(table["scale"])[:2] / 2
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() or any(out.glob("scene-*.json")):
        raise FileExistsError(f"Research layout pool already exists: {out}")
    rng = np.random.Generator(np.random.PCG64(seed))
    entries, rejected = [], 0
    while len(entries) < count:
        if rejected > 1000 * count:
            raise ValueError("No feasible layouts for the supplied geometry and table")
        poses = rng.uniform([-0.45, -0.25, -np.pi], [0.45, -0.10, np.pi], size=(2, 3))
        footprints = [
            polygons(geometry[label], obj["scale"], pose)
            for label, obj, pose in zip(("t", "target_t"), (block, pad), poses)
        ]
        outside = any(np.any(np.abs(poly - center) > half) for fp in footprints for poly in fp)
        if outside or any(intersect(a, b) for a in footprints[0] for b in footprints[1]):
            rejected += 1
            continue
        scene = copy.deepcopy(template)
        for item, (x, y, angle) in zip(instances(scene), poses):
            item["default_pos"][:2] = [x, y]
            item["default_ori"] = [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
        layout_id = len(entries)
        name = f"scene-{layout_id:06d}.json"
        (out / name).write_text(json.dumps(scene, allow_nan=False), encoding="utf8")
        entries.append({"layout_id": layout_id, "layout_hash": fingerprint(scene), "file": name})
    manifest = {
        "split": split,
        "seed": int(seed),
        "rejected_draws": rejected,
        "geometry": geometry,
        "template_hash": fingerprint(template),
        "layouts": entries,
    }
    if manifest["template_hash"] in REFERENCE_TEMPLATES:
        name = REFERENCE_TEMPLATES[manifest["template_hash"]]
        manifest["template_source"] = (
            "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/"
            f"1127bda94f172d757386945af3eb3a6754d1a4e6/Assets/Eval_Layout/RoboDojo/arx_x5/1/{name}"
        )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def load_layouts(directory):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    seen = set()
    for item in manifest["layouts"]:
        path = (root / item["file"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Scene outside the research layout directory")
        scene = json.loads(path.read_text(encoding="utf8"))
        digest = fingerprint(scene)
        if digest != item["layout_hash"] or digest in seen:
            raise ValueError(f"Invalid or repeated scene hash in {path}")
        seen.add(digest)
        yield ResearchLayout(item["layout_id"], digest, manifest["split"], scene)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    geometry = json.loads(args.geometry.read_text()) if args.geometry else GEOMETRY
    count, seed = SPLITS[args.split]
    count = count if args.count is None else args.count
    if count is None:
        parser.error("Provide --count for the training layout pool")
    report = generate_layouts(
        json.loads(args.template.read_text()),
        args.out,
        split=args.split,
        count=count,
        seed=seed if args.seed is None else args.seed,
        geometry=geometry,
    )
    print(f"Saved {len(report['layouts'])} layouts; rejected {report['rejected_draws']} draws.")


if __name__ == "__main__":
    main()
