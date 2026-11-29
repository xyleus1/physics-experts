import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from physics_experts.collector import collect_layout, near_contact, run_collection
from physics_experts.layouts import GEOMETRY, generate_layouts, load_layouts
from physics_experts.pilot import edit, summarize
from physics_experts.robodojo import RoboDojoRuntime, packed


def template():
    def instance(label):
        return {
            "label": label,
            "category_idx": 0,
            "scale": [1.0, 1.0, 1.0],
            "default_pos": [0.0, 0.0, 0.7725],
            "default_ori": [1.0, 0.0, 0.0, 0.0],
        }

    return {
        "Rigid": {"t": [instance("t")]},
        "Geometry": {"t_cushion": [instance("target_t")]},
        "Table": {
            "scale": [1.4, 1.1, 0.05],
            "default_pos": [0.0, -0.05, 0.74],
            "default_ori": [1.0, 0.0, 0.0, 0.0],
        },
    }


class FakeRuntime:
    """Deterministic fixture exercising reset, full command replay and ranking."""

    def __init__(self, drift=False):
        self.ticks = self.issued = self.ik_failures = self.resets = 0
        self.lift = False
        self.drift = drift
        self.e = np.zeros(16, np.float32)
        self.e[[3, 11]] = 1.0
        self.e[[2, 10]] = 0.78

    def reset(self, layout):
        self.step = 0
        self.resets += 1
        self.pos = np.array([0.01 if self.drift and self.resets > 1 else 0.0, 0.0, 0.0])
        self.goal = np.array([0.015, 0.001, 0.0])

    def done(self):
        return self.step >= 100

    def native_success(self):
        return False

    def provenance(self):
        return {"test_fixture": True}

    def measure(self):
        return {
            "block": self.pos.copy(),
            "goal": self.goal.copy(),
            "z": 0.7725,
            "quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "goal_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        }

    def observe(self):
        return dict(self.measure(), state=self.e.copy())

    def proposal(self):
        actions = np.tile(self.e, (32, 1))
        if self.step < 16:
            actions[:, [0, 8]] += 0.25
        return {
            "prefix": actions[:16],
            "raw_chunk": actions,
            "previous_raw_chunk": actions,
            "action_seed": 3,
            "video_seed": 33,
            "rgb": np.zeros((4, 3, 3, 64, 96), np.uint8),
            "rgb_valid": np.ones(4, bool),
            "cp_image": np.zeros((4, 4, 3), np.uint8),
            "cp_history": np.zeros((9, 4, 4, 3), np.uint8),
            "state": self.e,
            "instruction": "Push T",
        }

    def execute(self, command):
        if self.step >= 16:
            self.pos[:2] += 0.4 * command[:2] + 0.2 * command[8:10]
        self.step += 1
        self.issued += 1
        self.ticks += 10
        return np.ones(2, bool), np.stack((command[:7], command[8:15]))


def test_mesh_trigger_and_even_horizon_peak():
    runtime = FakeRuntime()
    runtime.reset(None)
    frame = runtime.observe()
    path = np.tile(runtime.e, (16, 1))
    assert near_contact(frame, path, template(), GEOMETRY)
    path[:, [0, 8]] = 0.039
    path[:, [1, 9]] = 0.029
    assert not near_contact(frame, path, template(), GEOMETRY)  # outside both T parts
    altered = edit(path, [1, -1, 0, 0])
    np.testing.assert_array_equal(altered[[0, 15]], path[[0, 15]])
    np.testing.assert_allclose((altered - path)[:, 0].max(), 0.004, atol=1e-8)
    np.testing.assert_array_equal(altered[:, 2:], path[:, 2:])


def test_collector_replays_and_costs(tmp_path):
    pool, out = tmp_path / "pool", tmp_path / "run"
    generate_layouts(template(), pool, split="pilot", count=1, seed=104729)
    (layout,) = load_layouts(pool)
    runtime = FakeRuntime()
    record = collect_layout(runtime, layout, out)
    assert record["status"] == "complete", record
    assert record["repeat_valid"] and record["winner_confirmed"]
    assert record["counts"]["policy_replans"] == 2
    assert record["counts"]["resets"] == 22
    assert record["counts"]["replay_commands"] == 21 * 16
    assert record["counts"]["branch_commands"] == 21 * 16
    assert record["counts"]["approach_commands"] == 16
    assert record["counts"]["physics_ticks"] == runtime.issued * 10
    base = out / f"layout-{layout.layout_hash}"
    with np.load(base / "anchor.npz", allow_pickle=False) as data:
        assert data["history"].shape == (4, 37)
        assert data["approach_commands"].shape == (16, 16)
        assert data["rgb"].shape == (4, 3, 3, 64, 96)
    with (
        np.load(base / "branch-confirmed_winner.npz") as fresh,
        np.load(base / f"branch-{record['winner_source']}.npz") as best,
    ):
        np.testing.assert_array_equal(fresh["commands"], best["commands"])
        np.testing.assert_array_equal(fresh["effect"], best["effect"])
    assert run_collection(runtime, {"layouts": pool, "output": out, "split": "pilot"}) == [
        "complete"
    ]
    assert runtime.resets == 22
    assert not summarize(out)["passed"]  # cannot pass a 24 layout gate on one anchor


def test_failed_replay_never_trains_or_improves_oracle(tmp_path):
    pool, out = tmp_path / "pool", tmp_path / "run"
    generate_layouts(template(), pool, split="pilot", count=1, seed=3)
    (layout,) = load_layouts(pool)
    record = collect_layout(FakeRuntime(drift=True), layout, out)
    assert record["status"] == "invalid_repeat"
    assert record["counts"]["failed_branches"] == 2
    assert record["counts"]["replay_commands"] == 32
    assert record["counts"]["branch_commands"] == 0
    assert summarize(out)["invalid_repeats"] == 1


def test_layout_hash_verification(tmp_path):
    out = tmp_path / "pool"
    generate_layouts(template(), out, split="train", count=2, seed=3)
    a, b = load_layouts(out)
    assert a.layout_hash != b.layout_hash
    scene = out / "scene-000000.json"
    altered = json.loads(scene.read_text())
    altered["Rigid"]["t"][0]["default_pos"][0] += 0.001
    scene.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="hash"):
        list(load_layouts(out))


def test_cohort_gate_and_resume_uses_only_previously_charged_approach(tmp_path):
    pool, out = tmp_path / "pool", tmp_path / "run"
    generate_layouts(template(), pool, split="pilot", count=1, seed=7)
    (layout,) = load_layouts(pool)
    runtime = FakeRuntime()
    screened = collect_layout(runtime, layout, out, phase="screen")
    assert screened["phase"] == "screened"
    assert runtime.resets == 3
    assert run_collection(runtime, {"layouts": pool, "output": out, "split": "pilot"}) == [
        "complete"
    ]
    assert runtime.resets == 22
    assert runtime.issued == 16 + 21 * (16 + 16)


def test_partially_issued_failed_command_stays_in_ledger(tmp_path):
    class BrokenAfterIssue(FakeRuntime):
        def execute(self, command):
            result = super().execute(command)
            if self.resets > 1 and self.step == 18:
                raise RuntimeError("physics interruption after the second command was issued")
            return result

    pool, out = tmp_path / "pool", tmp_path / "run"
    generate_layouts(template(), pool, split="pilot", count=1, seed=7)
    (layout,) = load_layouts(pool)
    record = collect_layout(BrokenAfterIssue(), layout, out)
    assert record["status"] == "invalid_repeat"
    assert record["counts"]["branch_commands"] == 4
    path = out / f"layout-{layout.layout_hash}" / "branch-nominal_a.npz"
    with np.load(path, allow_pickle=False) as data:
        assert data["commands"].shape == (2, 16)
        assert data["ik_ok"].shape == (2, 2)
        np.testing.assert_array_equal(data["completed_commands"], [True, False])


def test_native_adapter_records_final_joint_targets_and_iks(monkeypatch):
    robots = [
        SimpleNamespace(type="target", arm_name=f"{side}_arm", gripper_name=f"{side}_ee")
        for side in ("left", "right")
    ]
    manager = SimpleNamespace(
        robot_list=robots,
        process_name=lambda name: name + "_joint_state",
        get_real_endpose=lambda *args: {0: np.arange(7)},
        solve_ik=lambda **kw: {"status": "Success" if kw["robot"] is robots[0] else "Failure"},
    )
    values = {}
    for robot in robots:
        values[manager.process_name(robot.arm_name)] = {"position": [0.1, 0.2], "velocity": 0.0}
        values[manager.process_name(robot.gripper_name)] = {"position": [0.05, -0.05]}

    class Control:
        def get_action(self, robot_manager, env_idx):
            return values

    monkeypatch.setitem(
        sys.modules, "env.robot_manager.control_manager", SimpleNamespace(MetaControl=Control)
    )
    environment = SimpleNamespace(
        num_envs=1,
        eval_batch=False,
        task_name="push_T",
        robot_manager=manager,
        take_action_cnt=[0],
        sim_step=lambda: None,
    )
    executed = []

    def take_action(action):
        executed.append(packed(action))
        environment.take_action_cnt[0] += 1
        for robot in robots:
            manager.solve_ik(robot=robot)
        for _ in range(10):
            frame = Control()
            for robot in robots:
                frame.get_action(manager, env_idx=0)
            environment.sim_step()

    environment.take_action = take_action
    runtime = RoboDojoRuntime(environment, None)
    runtime.start_z = 0.7
    runtime.measure = lambda: {"z": 0.7}
    command = np.arange(16, dtype=np.float32)
    ok, measured = runtime.execute(command)
    np.testing.assert_array_equal(executed[0], command)
    np.testing.assert_array_equal(ok, [True, False])
    assert measured.shape == (2, 7)
    assert runtime.issued == 1 and runtime.ticks == 10 and runtime.ik_failures == 1
    assert np.asarray(runtime.joint_targets).shape == (10, 2, 6)
    np.testing.assert_allclose(runtime.joint_targets[-1][1], [0.1, 0.2, 0, 0, 0.05, -0.05])
