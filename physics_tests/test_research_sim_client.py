import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ENTRY = (
    Path(__file__).resolve().parents[1]
    / "vendor/bagel/benchmarks/robodojo/policy"
    / "Bagel_Robotics_1/research_sim_client.py"
)
spec = importlib.util.spec_from_file_location("research_sim_client", ENTRY)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def fixture_manager(n_rows):
    class Seeds:
        def init_eval(self):
            self.seed_info = dict.fromkeys(range(n_rows))
            self.seed_list = list(self.seed_info)
            self.ed_idx = len(self.seed_list)

    return Seeds


def test_frozen_cohort_lifts_only_native_episode_limit(tmp_path):
    (tmp_path / "evaluation.json").write_text(
        json.dumps({"layout_hashes": list(map(str, range(200)))})
    )
    count, collecting = launcher.research_cohort({"BAGEL_PHYSICS_EVAL_DIR": str(tmp_path)})
    native = SimpleNamespace(
        process_config=lambda cfg, task_name: ({**cfg, "native_task": task_name}, 25)
    )
    seeds = fixture_manager(200)
    launcher.configure(native, seeds, count, collecting)
    assert native.process_config({"stock": True}, "push_T") == (
        {"stock": True, "native_task": "push_T"},
        200,
    )
    manager = seeds()
    manager.init_eval()
    assert manager.ed_idx == 200 and manager.seed_list == list(range(200))


def test_collection_runs_one_outer_bootstrap_even_for_many_native_rows():
    count, collecting = launcher.research_cohort(
        {"PHYSICS_EXPERT_COLLECT_CONFIG": "collection.json"}
    )
    native = SimpleNamespace(process_config=lambda cfg, task_name: (cfg, 25))
    seeds = fixture_manager(25)
    launcher.configure(native, seeds, count, collecting)
    manager = seeds()
    manager.init_eval()
    assert manager.ed_idx == 1 and manager.seed_list == [0]
    assert native.process_config({}, "push_T") == ({}, 1)


def test_wrong_seed_directory_fails_before_running_policy():
    native = SimpleNamespace(process_config=lambda cfg, task_name: (cfg, 25))
    seeds = fixture_manager(25)
    launcher.configure(native, seeds, 200, False)
    with pytest.raises(ValueError, match="25"):
        seeds().init_eval()


def attempted_environment(tmp_path):
    from physics_experts.layouts import fingerprint

    paths, hashes = {}, []
    for index in range(3):
        scene = {"scene": index}
        path = tmp_path / f"scene-{index}.json"
        path.write_text(json.dumps(scene))
        paths[index] = {"scene_layout": str(path)}
        hashes.append(fingerprint(scene))
    config = {"layout_hashes": hashes, "method": "physics", "split": "locked_test"}

    class Env:
        num_envs = 1

        def __init__(self):
            self.take_action_cnt = [42]  # previous layout, not charged to the new one
            self.seed_manager = SimpleNamespace(seed_info=paths, seed_list=[0, 1, 2], ed_idx=3)

        def reset(self, *, seed, options):
            self.take_action_cnt = [0]
            if seed == [1]:
                raise RuntimeError("layout unstable during settling")

        def take_action(self, cmd):
            self.take_action_cnt[0] += 1
            raise ValueError("controller readback failed")

        def run_eval(self):
            self.take_action(None)

    return Env, config


def test_failed_native_reset_records_only_its_actual_layout(tmp_path):
    env_class, config = attempted_environment(tmp_path)
    env = launcher.observe_native_attempts(env_class(), tmp_path, config)
    with pytest.raises(RuntimeError, match="settling"):
        env.reset(seed=[1])
    rows = list(tmp_path.glob("episode-*.json"))
    assert len(rows) == 1
    row = json.loads(rows[0].read_text())
    assert row["layout_hash"] == config["layout_hashes"][1] and not row["native_success"]
    assert (row["phase"], row["attempted_commands"], row["executed_commands"]) == (
        "native_reset",
        0,
        0,
    )
    resumed = launcher.observe_native_attempts(env_class(), tmp_path, config)
    assert resumed.seed_manager.seed_list == [0, 2]


def test_native_failure_charges_issued_commands_and_preserves_hook_row(tmp_path):
    env_class, config = attempted_environment(tmp_path)
    env = launcher.observe_native_attempts(env_class(), tmp_path, config)
    env.reset(seed=[0])
    with pytest.raises(ValueError, match="readback"):
        env.run_eval()
    first = tmp_path / f"episode-{config['layout_hashes'][0]}.json"
    row = json.loads(first.read_text())
    assert row["attempted_commands"] == row["executed_commands"] == 1
    env.reset(seed=[2])
    written = tmp_path / f"episode-{config['layout_hashes'][2]}.json"
    written.write_text("already written by hook")
    with pytest.raises(ValueError, match="readback"):
        env.run_eval()
    assert written.read_text() == "already written by hook"
