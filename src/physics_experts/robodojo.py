"""Single-environment adapter for Bagel's pinned RoboDojo / XPolicyLab client."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import uuid
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _arr(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def packed(action):
    return (
        np.concatenate(
            [
                np.asarray(action[key]).reshape(-1)
                for key in (
                    "left_ee_pose",
                    "left_ee_joint_state",
                    "right_ee_pose",
                    "right_ee_joint_state",
                )
            ]
        )
        .astype(np.float32)
        .reshape(16)
    )


def unpack(command):
    a = np.asarray(command, dtype=np.float32).reshape(16)
    return {
        "left_ee_pose": a[:7],
        "left_ee_joint_state": a[7:8],
        "right_ee_pose": a[8:15],
        "right_ee_joint_state": a[15:16],
    }


def planar(position, quaternion):
    w, x, y, z = quaternion
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([position[0], position[1], yaw])


class RoboDojoRuntime:
    def __init__(self, env, model_client):
        if env.num_envs != 1 or env.eval_batch:
            raise ValueError("Use one native, non-batch RoboDojo environment per collector")
        if env.task_name not in {"push_T", "push_T_random"}:
            raise ValueError(f"Unsupported physics task {env.task_name}")
        self.env = env
        self.client = model_client
        self.client_id = uuid.uuid4().hex
        self.ticks = 0
        self.issued = 0
        self.ik_failures = 0
        self.lift = False
        self.capture = True

    def reset(self, layout):
        # The native seed selects a saved-layout *row*, not randomly drawn poses.
        # Supply the frozen research scene through the same saved-layout pipeline.
        env = self.env

        def counted_step(*args, **kwargs):
            result = native_step(*args, **kwargs)
            self.ticks += 1
            return result

        native_step = env.sim_step
        with (
            patch.object(env.seed_manager, "get_seed_scene_info", return_value=layout.scene),
            patch.object(env, "sim_step", side_effect=counted_step),
        ):
            env.reset(seed=[layout.layout_id])
        env.run_reward()  # native reset clears all reward registrations
        self.client.call(func_name="reset_client", obs={"_vpp2_client_id": self.client_id})
        self.start_z = self.measure()["z"]
        self.lift = False

    def done(self):
        return bool(self.env.is_episode_end())

    def native_success(self):
        return bool(self.env.end_flag[0] and self.env.success[0])

    def termination_reason(self):
        if self.native_success():
            return "success"
        if 0 in self.env.unstable_envs:
            return "unstable_simulation"
        if self.env.take_action_cnt[0] >= self.env.step_lim:
            return "timeout"
        return "task_failure"

    def provenance(self):
        versions = {}
        for name, obj, expected in [
            ("robodojo", self.env, "f57e1633ffed59761bc8e568cfe7530c4b33381c"),
            ("xpolicylab", self.client, "6baccd57ff958570d0db1588370289ee36c8bb70"),
        ]:
            folder = Path(inspect.getfile(type(obj))).resolve().parent
            try:
                git = subprocess.run(
                    ["git", "-C", str(folder), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                actual = git.stdout.strip() if git.returncode == 0 else None
            except OSError:
                actual = None
            versions[name] = {"expected": expected, "detected": actual}
            if actual and actual != expected:
                raise ValueError(f"{name} is at {actual}; expected {expected}")
        info = self.client.call(func_name="physics_policy_info")
        identity = "790bffc9464fa7a026aa43b217aec2033d186895cad643166daa0bcc01914d5c"
        if info.get("method") != "stock" or info.get("checkpoint_identity") != identity:
            raise ValueError(f"Collection requires the pinned stock cp1000 policy: {info}")
        if info.get("task") != self.env.task_name:
            raise ValueError("The policy server and environment are configured for different tasks")
        if int(self.env.obs_manager.collect_freq) != 25 or not np.isclose(self.env.dt, 0.004):
            raise ValueError("Expected native 25 Hz control and 4 ms physics")
        return {
            "policy": info,
            "revisions": versions,
            "task": self.env.task_name,
            "profile": self.env.config_name,
            "control_hz": self.env.obs_manager.collect_freq,
            "physics_dt_s": self.env.dt,
            "controller": "native EE16 IK / interpolation",
        }

    def measure(self):
        manager = self.env.scene_manager.layout_manager
        pos, quat = manager.get_instance_pose(0, label="t", relative=True)
        goal, gquat = manager.get_instance_pose(0, label="target_t", relative=True)
        pos, quat, goal, gquat = map(_arr, (pos, quat, goal, gquat))
        if not all(np.isfinite(item).all() for item in (pos, quat, goal, gquat)):
            raise ValueError("Nonfinite native object pose")
        return {
            "block": planar(pos, quat),
            "goal": planar(goal, gquat),
            "quat": quat,
            "goal_quat": gquat,
            "z": float(pos[2]),
        }

    def observe(self):
        obs = self.env.get_obs()
        tagged = dict(obs, _vpp2_client_id=self.client_id, _physics_record_rgb=self.capture)
        self.client.call(func_name="update_obs", obs=tagged)
        return dict(self.measure(), state=packed(obs["state"]))

    def proposal(self, capture=True):
        query = {"_vpp2_client_id": self.client_id}
        if capture:
            query["_physics_proposal"] = True
        result = self.client.call(func_name="get_action", obs=query)
        if capture:
            return result
        return {"actions": result, "prefix": np.stack([packed(a) for a in result])}

    def execute(self, command):
        # Instrument the actual IK / physics calls. Failed IK can silently drop
        # one arm while take_action still increments its command counter.
        env, manager = self.env, self.env.robot_manager
        native_ik, native_step = manager.solve_ik, env.sim_step
        ok = np.zeros(2, dtype=bool)
        self.joint_targets = []
        from env.robot_manager.control_manager import MetaControl

        native_action = MetaControl.get_action
        previous_control = None

        def get_action(control, robot_manager, env_idx):
            nonlocal previous_control
            values = native_action(control, robot_manager, env_idx)
            if control is not previous_control:
                # MetaControl applies its gripper slew clamp inside get_action.
                # The same object is consulted again for the other arm.
                arms = {}
                for robot in robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    arm_key = robot_manager.process_name(robot.arm_name)
                    grip_key = robot_manager.process_name(robot.gripper_name)
                    arm = _arr(values[arm_key]["position"]).ravel()
                    vel = np.broadcast_to(_arr(values[arm_key]["velocity"]), arm.shape)
                    grip = _arr(values[grip_key]["position"]).ravel()
                    arms[robot.arm_name.split("_")[0]] = np.r_[arm, vel, grip]
                self.joint_targets.append(np.stack([arms["left"], arms["right"]]))
                previous_control = control
            return values

        def solve(*args, **kwargs):
            value = native_ik(*args, **kwargs)
            side = kwargs["robot"].arm_name.split("_")[0]
            ok[("left", "right").index(side)] = value["status"] == "Success"
            if value["status"] != "Success":
                self.ik_failures += 1
            return value

        def step(*args, **kwargs):
            result = native_step(*args, **kwargs)
            self.ticks += 1
            return result

        before = env.take_action_cnt[0]
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(manager, "solve_ik", side_effect=solve))
                stack.enter_context(patch.object(env, "sim_step", side_effect=step))
                stack.enter_context(patch.object(MetaControl, "get_action", new=get_action))
                env.take_action(unpack(command))
        finally:
            self.issued += int(env.take_action_cnt[0] - before)
        if env.take_action_cnt[0] == before:
            raise RuntimeError("RoboDojo rejected command before native execution")
        reached = {}
        for robot in manager.robot_list:
            if robot.type == "target":
                reached[robot.arm_name.split("_")[0]] = _arr(
                    manager.get_real_endpose(robot, [0])[0]
                )
        current = self.measure()
        self.lift |= current["z"] - self.start_z > 0.01
        return ok, np.stack([reached["left"], reached["right"]])


def eval_one_episode(TASK_ENV, model_client):
    """Invoked by Bagel's deployment hook in the simulator's Python process."""
    from .collector import run_collection

    cfg = json.loads(Path(os.environ["PHYSICS_EXPERT_COLLECT_CONFIG"]).read_text(encoding="utf8"))
    # Native run_eval normally accounts the current episode towards its official
    # result. A research collection uses its own ledger; request a single outer
    # eval episode and never mix the native wrapper result into benchmark results.
    runtime = RoboDojoRuntime(TASK_ENV, model_client)
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    initial_tick = getattr(TASK_ENV.sim, "current_time_step_index", None)
    with (output / "launcher_attempts.jsonl").open("a", encoding="utf8") as log:
        json.dump(
            {
                "native_bootstrap_resets": 1,
                "native_bootstrap_commands": int(TASK_ENV.take_action_cnt[0]),
                "physics_step_index_at_entry": int(initial_tick)
                if initial_tick is not None
                else None,
            },
            log,
            allow_nan=False,
        )
        log.write("\n")
    run_collection(runtime, cfg)
