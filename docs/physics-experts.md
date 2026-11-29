# Frame-conditioned Bagel experiments

## What runs on the robot

The unmodified cp1000 video branch supplies its usual context. A separate small CNN reads twelve RGB images per replan, covering the last four observations from the head and two wrist cameras. It shares weights across cameras, keeps a 2×3 feature grid, and fuses the temporal features into 64 values. A zero-initialized linear projection conditions Bagel’s action tokens before the first action-transformer block. The encoder runs once per replan and Bagel reuses its output during the ten Euler steps. A rank-eight update on the action output head is common to all fine-tuning arms.

The resulting single 32×16 trajectory goes through the released 90/10 temporal ensemble. RoboDojo executes up to 16 commands before replanning. At training time an auxiliary two-layer network predicts the observed block motion from the physics vector, robot state and issued commands. Its weights are excluded from the deployable checkpoint.

## Install the policy and simulator

Use separate Linux environments and the [upstream evaluation guide](../vendor/bagel/docs/EVALUATION.md). The policy reference uses Python 3.10, CUDA 13.0, BF16 and a 96 GB GPU. The simulator uses Isaac Sim 5.1, Isaac Lab 2.3, the ARX X5 assets and the RoboDojo Python 3.11 environment. The pinned RoboDojo checkout must contain the pinned XPolicyLab checkout in its expected location. Install the simulator assets using its official guide.

Set `ROBODOJO` to that checkout, `SIM_ENV` to its conda environment name and `NATIVE_LAYOUTS` to the installed `Assets/Eval_Layout/RoboDojo/arx_x5` directory. Run the following from the physics-experts repository root. Use a dedicated XPolicyLab checkout so its installed adapter comes from this branch.

```bash
export ROOT="$PWD" XPL="$ROBODOJO/XPolicyLab"
export POLICY="$XPL/policy/Bagel_Robotics_1"
export BAGEL_PACKAGE_ROOT="$ROOT/vendor/bagel"
export BAGEL_BUNDLE="$ROOT/weights/cp1000"
export BAGEL_WAN_ROOT="$ROOT/weights/wan"
export POLICY_GPU=0 SIM_GPU=0

git -C "$ROBODOJO" rev-parse HEAD   # f57e1633ffed59761bc8e568cfe7530c4b33381c
git -C "$XPL" rev-parse HEAD        # 6baccd57ff958570d0db1588370289ee36c8bb70
python vendor/bagel/scripts/install_adapter.py --xpolicylab "$XPL"
PYTHON_BIN=python3.10 bash "$POLICY/install.sh" "$POLICY/.venv"
export PY="$POLICY/.venv/bin/python"
"$PY" -m pip install -e "$ROOT/src/physics_experts[policy]"
conda run -n "$SIM_ENV" python -m pip install -e "$ROOT/src/physics_experts"
export PYTHONPATH="$ROOT/vendor/bagel/src:$ROOT/src:$ROBODOJO:$XPL${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m bagel_robotics.inference.download --manifest configs/physics/cp1000.artifacts.json \
    --bundle "$BAGEL_BUNDLE" --wan-root "$BAGEL_WAN_ROOT"
```

The downloader verifies six cp1000 files and the separately pinned Wan encoder assets. The corrected manifest changes only the inaccessible HF revision in the original downloader manifest. Qualifying noncommercial use, company use and training restrictions are specified in the [weight terms](../vendor/bagel/WEIGHTS-LICENSE.md).

## 1. Check the real checkpoint

Use a clean, unmodified Bagel checkout for the reference. The parity runner starts three separate processes to fit one model in memory at a time. It feeds 17 synthetic observations through the public adapter and compares raw predictions, ensemble state, executable prefixes and unpacked commands on the first two replans. The third pass runs with an active, zero-initialized physics adapter. Hashes and the pass/fail result are saved even if a model comparison fails.

```bash
git clone https://github.com/bageldotcom/Bagel-Robotics-1.git runs/stock-bagel
git -C runs/stock-bagel checkout --detach 5ee336773d06019ff3d260ac4a9124f69d7dd7f7
"$PY" -m physics_experts parity --stock runs/stock-bagel --integrated vendor/bagel \
    --bundle "$BAGEL_BUNDLE" --wan-root "$BAGEL_WAN_ROOT" --output runs/parity.json
```

## 2. Generate independent layouts and run the pilot

Use the native [template scene](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/1127bda94f172d757386945af3eb3a6754d1a4e6/Assets/Eval_Layout/RoboDojo/arx_x5/1/push_T_0.json) installed with the simulator assets. This command preserves that scene’s asset geometry and draws new block and pad poses. It records rejected draws, split seeds and content hashes. The separate transfer template is `push_T_random_0.json`; use `--geometry` with measured footprint rectangles and top height for a new mesh.

```bash
export TEMPLATE="$NATIVE_LAYOUTS/1/push_T_0.json"
"$PY" -m physics_experts layouts --template "$TEMPLATE" --out runs/layouts/pilot \
    --split pilot --count 24 --seed 104729
"$PY" -m physics_experts collect --layouts runs/layouts/pilot --output runs/pilot \
    --split pilot --config runs/collect-pilot.json
PHYSICS_EXPERT_COLLECT_CONFIG="$ROOT/runs/collect-pilot.json" EVAL_ENV_TYPE=sim \
    bash "$POLICY/eval.sh" RoboDojo push_T default arx_x5 ee 1 "$POLICY_GPU" "$SIM_GPU" "$POLICY/.venv" "$SIM_ENV"
"$PY" -m physics_experts validate runs/pilot
"$PY" -m physics_experts oracle runs/pilot
```

The stock policy proposes the approach. The collector restores each scene and replays the recorded native commands to the same replan. It checks wrist and block pose before each branch. Each eligible anchor schedules two nominal executions, eight signed 4 mm probes, eight signed 2 mm probes, a fresh confirmation of the best 4 mm probe, the bounded correction and an equal-norm random control. The pilot has at most 504 branches and 8,064 post-anchor commands. Approaches, repeated approaches and failures incur additional cost.

The duplicate gate uses 1 mm XY, 1° quaternion separation and matching IK/termination. At most 10% of attempted anchors may fail. To proceed, the fresh correction must win above repeat noise on at least 17 of 24 prescribed layouts, give a median relative gain of at least 10%, beat random in median, and introduce zero new lifts. Missing anchors remain in the denominator. The JSONL records and NPZ sidecars contain measured commands, per-arm IK, low-level targets, wrist motion and object poses. A truncated branch retains the number of commands actually issued. An interrupted attempt is retained in the ledger. Use a distinct run directory for a new attempt and retain its earlier costs.

## 3. Fit the three comparison arms

After the pilot passes, repeat layout generation and collection with `--split train --seed 130363`, a new layout directory and a new output directory. Choose enough training layouts to cover the paid command budget. The pilot labels are excluded from fitting. Every arm receives the same ordered prefix of the training corpus. Only fresh confirmed improvements above repeat noise can supply a corrected action target. For later replans a post-ensemble XY edit of δ requires changing the raw prediction by δ/0.9. The reader checks the nominal and corrected targets against the released ensemble.

```bash
for arm in ordinary encoder_only physics; do
    "$PY" -m physics_experts train --run runs/train --pilot-run runs/pilot \
        --bundle "$BAGEL_BUNDLE" --wan-root "$BAGEL_WAN_ROOT" \
        --arm "$arm" --budget 25000 --seed 17 --output "weights/${arm}-25k.pt"
done
```

`ordinary` learns only the action-head correction. `encoder_only` adds the camera encoder and uses the same imitation loss. `physics` also learns measured displacement and signed within-anchor outcome differences. All three use Bagel’s existing action noise scheduler and a masked flow-matching loss on the observed 16-command prefix. Known and unknown contact modes can both provide measured finite differences. Those differences are not instantaneous derivatives. At budget rungs 25k, 100k and 400k the training share is 70%. Incomplete layout groups at the boundary supply no training labels. The remaining allocation is available for development and calibration. The checkpoint records training commands, fit seed and source-layout hashes.

## 4. Evaluate on the same scenes

Generate the locked set with `--split locked_test --count 200 --seed 206369`. For transfer use the related pushing task’s own template, `--split transfer --count 200 --seed 231701`, and launch `push_T_random`. Frozen native scenes are staged in a dedicated seed directory. Use the same policy seed for every method. Each run checks the loaded policy and native scene identity. Change the output path for each fit and budget.

```bash
"$PY" -m physics_experts layouts --template "$TEMPLATE" --out runs/layouts/locked \
    --split locked_test --count 200 --seed 206369
for arm in stock ordinary encoder_only physics; do
    adapter=()
    if [[ "$arm" != stock ]]; then adapter=(--adapter "$ROOT/weights/${arm}-25k.pt"); fi
    "$PY" -m physics_experts evaluate run --layouts runs/layouts/locked \
        --native-layout-dir "$NATIVE_LAYOUTS/206369" --output "runs/locked/$arm" \
        --method "$arm" "${adapter[@]}" --policy-seed 1 --task push_T -- \
        bash "$POLICY/eval.sh" RoboDojo push_T default arx_x5 ee 206369 \
        "$POLICY_GPU" "$SIM_GPU" "$POLICY/.venv" "$SIM_ENV"
done
"$PY" -m physics_experts evaluate report runs/locked/{stock,ordinary,encoder_only,physics}
```

The policy receives RGB, instruction and native robot state. Simulator object/goal pose is used by the evaluator to measure alignment. Native full-episode success includes orientation, lift and the arms returning home. Report paired success gains with layout-level bootstrap intervals, rescues, broken successes, command totals and decision latency. Compare fit seeds 17, 29 and 43 in separate reports. The key comparison is `physics` against `encoder_only` and `ordinary` at the same paid interaction budget.

## CPU verification

With the repository's physics and pinned Bagel inference dependencies installed, run `python -m pytest -q physics_tests`. These tests use actual action-policy components, deterministic replay fixtures and small trainable policies. Hardware parity and trial outcomes come from the separate CUDA and native simulation runs above.
