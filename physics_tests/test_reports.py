import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_collector_replay import FakeRuntime, template

from physics_experts.collector import collect_layout
from physics_experts.evaluation import eval_one_episode, report, stage
from physics_experts.layouts import generate_layouts, load_layouts
from physics_experts.parity import compare, observation
from physics_experts.validation import validate_run


def test_checked_collector_ledger(tmp_path):
    generate_layouts(template(), tmp_path / "pool", split="pilot", count=1, seed=5)
    (layout,) = load_layouts(tmp_path / "pool")
    directory = tmp_path / "collected"
    manifest = collect_layout(FakeRuntime(), layout, directory)
    assert manifest["status"] == "complete"
    assert validate_run(directory) == {
        "layout_attempts": 1,
        "branches": 21,
        "executed_commands": 688,
    }
    path = directory / f"layout-{layout.layout_hash}" / "manifest.json"
    manifest["counts"]["branch_commands"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="accounting"):
        validate_run(directory)


def test_byte_comparison_includes_sign_of_zero():
    compare({"v": np.array([0.0])}, {"v": np.array([0.0])})
    with pytest.raises(ValueError, match="Byte parity"):
        compare({"v": np.array([0.0])}, {"v": np.array([-0.0])})
    assert not np.array_equal(
        observation(0)["vision"]["cam_head"]["color"], observation(1)["vision"]["cam_head"]["color"]
    )


def test_native_evaluation_cadence_and_paired_report(tmp_path, monkeypatch):
    pool, native = tmp_path / "pool", tmp_path / "native"
    generate_layouts(template(), pool, split="locked_test", count=1, seed=9)
    (layout,) = stage(pool, native, "push_T")
    path = native / "push_T_000000.json"

    class Env:
        num_envs = 1
        env_seeds = (0,)
        seed_manager = SimpleNamespace(seed_info={0: {"scene_layout": str(path)}})

        def __init__(self, success):
            self.success = [success]
            self.issued = 0
            self.scene_manager = SimpleNamespace(layout_manager=self)

        def get_obs(self):
            return {"step": self.issued}

        @property
        def take_action_cnt(self):
            return [self.issued]

        def is_episode_end(self):
            return self.issued == 19

        def take_action(self, action):
            self.issued += 1

        def get_instance_pose(self, env_idx, label, relative):
            return [0, 0, 1], [1, 0, 0, 0]

    class Client:
        def __init__(self, method):
            self.calls, self.method = [], method

        def call(self, func_name, obs=None):
            self.calls.append((func_name, obs))
            if func_name == "get_action":
                return [{} for _ in range(16)]
            if func_name == "physics_policy_info":
                return {"method": self.method, "seed": 1, "task": "push_T"}

    paths = []
    for method in ("stock", "physics"):
        env, client = Env(method == "physics"), Client(method)
        out = tmp_path / method
        out.mkdir()
        config = {
            "method": method,
            "split": layout.split,
            "task": "push_T",
            "layout_hashes": [layout.layout_hash],
            "policy_seed": 1,
        }
        (out / "evaluation.json").write_text(json.dumps(config))
        monkeypatch.setenv("BAGEL_PHYSICS_EVAL_DIR", str(out))
        eval_one_episode(env, client)
        assert [v["step"] for k, v in client.calls if k == "update_obs"] == list(range(19))
        assert sum(k == "get_action" for k, v in client.calls) == 2
        paths.append(out)
    comparison = report(paths)
    assert comparison["physics"]["vs_stock"]["paired_ci95"] == [1.0, 1.0]
    assert comparison["stock"]["executed_commands"] == 19
    (native / "push_T_000000.json").write_text("{}")
    with pytest.raises(FileExistsError):
        stage(pool, native, "push_T")
