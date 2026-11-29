"""Rank measured pushes, solve bounded directional corrections and score a pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

SCALE = np.array([0.007, 0.007, np.deg2rad(7.0)])
CHANNELS = (0, 1, 8, 9)


def difference(end, start):
    delta = np.asarray(end) - np.asarray(start)
    delta = delta.astype(float, copy=True)
    delta[..., 2] = np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))
    return delta


def error(pose, goal):
    return float(np.linalg.norm(difference(goal, pose) / SCALE))


def quat_angle(q1, q2):
    a, b = np.asarray(q1), np.asarray(q2)
    dot = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(2 * np.arccos(np.clip(dot, 0.0, 1.0)))


def edit(prefix, coefficients):
    edited = np.array(prefix, copy=True)
    c = np.asarray(coefficients)
    if edited.shape != (16, 16) or c.shape != (4,) or not np.all(np.abs(c) <= 1):
        raise ValueError("Expected 16x16 physical prefix and four bounded finite coefficients")
    profile = np.sin(np.pi * np.arange(16) / 15.0) ** 2
    profile /= profile.max()  # even-length horizon still reaches exactly 4 mm
    profile[[0, -1]] = 0.0
    for column, value in zip(CHANNELS, c):
        if value != 0:
            edited[1:-1, column] += 0.004 * profile[1:-1] * value
    return edited


def probe_name(radius, axis, sign):
    return f"probe_{radius}mm_{axis}_{'plus' if sign > 0 else 'minus'}"


def solve(rows, goal):
    # Construct the centered derivative at 4 mm. 2 mm is an independent
    # response-radius ablation, never a post-hoc choice of the better fit.
    direction = np.stack(
        [
            difference(
                rows[probe_name(4, j, 1)]["end_pose"], rows[probe_name(4, j, -1)]["end_pose"]
            )
            / 2
            for j in range(4)
        ],
        axis=1,
    )
    base = np.asarray(rows["nominal_a"]["end_pose"])
    center = base + difference(rows["nominal_b"]["end_pose"], base) * 0.5
    jac = np.vstack([direction / SCALE[:, None], np.sqrt(0.1) * np.eye(4)])
    residual = np.r_[difference(goal, center) / SCALE, np.zeros(4)]
    result = lsq_linear(jac, residual, bounds=(-1.0, 1.0))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Bounded correction solve failed")
    return result.x


def permuted(c, layout_id):
    rng = np.random.default_rng(np.random.SeedSequence([9689, layout_id]))
    for _ in range(64):
        other = rng.permutation(c) * rng.choice([-1, 1], size=4)
        if not np.any(c) or not np.array_equal(other, c):
            return other
    return -c


def summarize(directory):
    manifests = [
        json.loads(p.read_text(encoding="utf8"))
        for p in sorted(Path(directory).glob("layout-*/manifest.json"))
    ]
    pilot = [m for m in manifests if m["split"] == "pilot"]
    ids = {m["layout_id"] for m in pilot}
    if len(ids) != len(pilot) or not ids.issubset(range(24)):
        raise ValueError("Expected at most 24 distinct prespecified pilot layouts")
    wins = violations = attempts = invalid = 0
    gains, contrasts = [], []
    for item in pilot:
        if item["anchor_id"] is not None:
            attempts += 1
            invalid += not item.get("repeat_valid", False)
        outcome = item.get("oracle", {})
        wins += int(outcome.get("win", False))
        gains.append(outcome.get("relative_gain", 0.0))
        contrasts.append(outcome.get("random_contrast", 0.0))
        violations += int(item.get("new_lift_violation", False))
    gains.extend([0.0] * (24 - len(gains)))
    contrasts.extend([0.0] * (24 - len(contrasts)))
    repeat_pass = attempts > 0 and invalid / attempts <= 0.10
    complete = len(pilot) == 24 and all(m["status"] != "collecting" for m in pilot)
    gain, contrast = float(np.median(gains)), float(np.median(contrasts))
    return {
        "denominator": 24,
        "recorded": len(pilot),
        "complete": complete,
        "attempted_anchors": attempts,
        "invalid_repeats": invalid,
        "repeat_pass": repeat_pass,
        "wins": wins,
        "median_relative_gain": gain,
        "median_random_contrast": contrast,
        "new_lift_violations": violations,
        "passed": bool(
            complete
            and repeat_pass
            and wins >= 17
            and gain >= 0.10
            and contrast > 0
            and violations == 0
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize(args.directory), indent=2))


if __name__ == "__main__":
    main()
