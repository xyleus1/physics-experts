"""Run the pinned RoboDojo simulator loop on a research cohort with an explicit size."""

import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4


def research_cohort(environ):
    collect = environ.get("PHYSICS_EXPERT_COLLECT_CONFIG")
    evaluate = environ.get("BAGEL_PHYSICS_EVAL_DIR")
    if bool(collect) == bool(evaluate):
        raise ValueError("Select exactly one of research collection or frozen-layout evaluation")
    if collect:
        return 1, True
    config = json.loads((Path(evaluate) / "evaluation.json").read_text(encoding="utf-8"))
    layouts = config["layout_hashes"]
    if not layouts or len(set(layouts)) != len(layouts):
        raise ValueError("Research evaluation needs a nonempty ordered set of frozen layouts")
    return len(layouts), False


def configure(native, seed_manager, count, collecting):
    original_process_config = native.process_config
    original_init_eval = seed_manager.init_eval

    def process_config(config, task_name):
        if task_name not in ("push_T", "push_T_random"):
            raise ValueError(f"Unsupported research task: {task_name}")
        config, _native_limit = original_process_config(config, task_name=task_name)
        # The release sets both pushing tasks to 25 and EVAL_NUM can only lower that limit.
        return config, count

    def init_eval(manager, *args, **kwargs):
        result = original_init_eval(manager, *args, **kwargs)
        if collecting:
            if not manager.seed_info:
                raise ValueError(
                    "Collection requires one staged native push_T layout for bootstrap"
                )
            # Collection drives its complete layout stream inside a single deployment hook.
            # Exhaust this outer queue even if native classifies the bootstrap row as unstable.
            manager.seed_list = manager.seed_list[:1]
            manager.ed_idx = len(manager.seed_list)
        elif len(manager.seed_info) != count:
            raise ValueError(
                f"Research manifest has {count} layouts, native seed directory has {len(manager.seed_info)}"
            )
        return result

    native.process_config = process_config
    seed_manager.init_eval = init_eval


def observe_native_attempts(env, directory, config):
    """Account for reset and pre-deployment failures that the native loop catches."""
    from physics_experts.layouts import fingerprint

    expected = config["layout_hashes"]
    if env.num_envs != 1 or len(expected) != len(env.seed_manager.seed_info):
        raise ValueError("Research evaluation requires one environment and the exact layout cohort")
    for index, digest in enumerate(expected):
        actual_path = Path(env.seed_manager.seed_info[index]["scene_layout"])
        if fingerprint(json.loads(actual_path.read_text(encoding="utf-8"))) != digest:
            raise ValueError(f"Native scene {actual_path} disagrees with the evaluation manifest")

    def row_path(index):
        return directory / f"episode-{expected[index]}.json"

    # A native restart can precede persistence of its own resume manifest. A research
    # row already written by this launcher or the deployment hook is a measured attempt.
    manager = env.seed_manager
    manager.seed_list = [index for index in manager.seed_list if not row_path(index).exists()]
    manager.ed_idx = len(manager.seed_list)
    attempt = None

    def record_failure(error, phase):
        if attempt is None:
            return
        index = attempt["index"]
        dest = row_path(index)
        if dest.exists():
            return
        record = {
            "layout_hash": expected[index],
            "method": config["method"],
            "split": config["split"],
            "status": "failure",
            "native_success": False,
            "error": f"{type(error).__name__}: {error}",
            "phase": phase,
            "executed_commands": attempt["issued"],
            "attempted_commands": attempt["attempted"],
            "decision_ms": [],
            "replans": 0,
        }
        # Atomic first-writer wins. An action-hook row carries its own detailed latency and cost.
        with tempfile.NamedTemporaryFile(
            "w", dir=directory, encoding="utf-8", delete=False
        ) as handle:
            temp = Path(handle.name)
            json.dump(record, handle, allow_nan=False)
        try:
            os.link(temp, dest)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)

    native_reset, native_run, native_action = env.reset, env.run_eval, env.take_action

    def reset(seed=None, options=None):
        nonlocal attempt
        attempt = None
        if seed is not None and len(seed) == 1 and seed[0] is not None:
            index = int(seed[0])
            if index < 0 or index >= len(expected):
                raise ValueError(f"Attempted unknown native scene index {index}")
            attempt = {"index": index, "attempted": 0, "issued": 0}
        try:
            return native_reset(seed=seed, options=options)
        except Exception as error:
            record_failure(error, "native_reset")
            raise

    def take_action(*args, **kwargs):
        if attempt is None:
            return native_action(*args, **kwargs)
        attempt["attempted"] += 1
        issued_before = int(env.take_action_cnt[0])
        try:
            return native_action(*args, **kwargs)
        finally:
            attempt["issued"] += int(env.take_action_cnt[0]) - issued_before

    def run_eval():
        try:
            result = native_run()
            if attempt is not None and not row_path(attempt["index"]).exists():
                raise RuntimeError("Native evaluation returned without a deployment episode record")
            return result
        except Exception as error:
            record_failure(error, "native_evaluation")
            raise

    env.reset, env.take_action, env.run_eval = reset, take_action, run_eval
    return env


def main():
    count, collecting = research_cohort(os.environ)
    os.environ["EVAL_NUM"] = str(count)
    os.environ.setdefault("ROBODOJO_RUN_ID", f"physics-{uuid4().hex}")
    # Preserve Isaac's AppLauncher initialization order. Importing native.main initializes
    # the app and parses the real CLI; its simulation loop starts only on native.main().
    from src.eval_client import main as native  # isort: split

    from env.seed_manager.seed_manager import SeedManager

    configure(native, SeedManager, count, collecting)
    if not collecting:
        directory = Path(os.environ["BAGEL_PHYSICS_EVAL_DIR"])
        config = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
        native_create = native.create_eval_env

        def create_eval_env(*args, **kwargs):
            return observe_native_attempts(native_create(*args, **kwargs), directory, config)

        native.create_eval_env = create_eval_env
    native.main()


if __name__ == "__main__":
    main()
