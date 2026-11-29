# Physical-effect guidance for VPP2

Can a robot use a few measured changes in object motion to improve an action sequence it already knows how to generate? This research scaffold specifies that test for the full pretrained VPP2 policy. It contains the protocol, source audit, model interfaces, and data contract. The model integrations and experimental results are future work.

## The first test

Start with the dense RoboDojo `joint2b_s100000` video and Action2B pair. VPP2 uses its video features to propose 32 dual-arm end-effector commands. The released controller receives the first 24. A separate expert would predict how a small change to those 24 commands moves a T-shaped block toward a visible pad. The proposed first experiment measures that response directly in simulation, before fitting any expert. [Upstream checkpoint manifest](https://huggingface.co/Haodong082399/VPP2/blob/04824ddb3aae11f13db50984ed7d540c3b77dd9f/checkpoints/joint2b_s100000/manifest.json) · [RoboDojo task](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/08b7ee46034c3d0c8a389b2b7bfc138f4d55ee4d/task/RoboDojo/tasks/push_T.py#L15-L33)

The closest precedent, A²WM, found that a differentiated forward model achieved higher success on its PushT test than its explicit response matrix, while the explicit matrix was faster. That result motivates testing both here using identical interventions and a single bounded solve. [A²WM, Tables I–IV](https://arxiv.org/html/2611.15011v4#S4)

## Where your model plugs in

1. Implement `VideoProvider.encode` for your video model and `ActionProvider.propose` for your action generator. The two exchange an opaque video context. The physics interface takes the physical command proposal, so it also works with the released VPP2 adapter.
2. Establish a pass-through baseline with identical observations, history, seeds, and decoded commands. The first live hook belongs in `Model._infer_actions`, immediately after selecting the executable prefix and before unpacking EE16 controller commands. [Upstream prefix boundary](https://github.com/roboterax/video-prediction-policy-2/blob/a103a1e1784d3e45014549a82238894d3ed85959/policy/VPP2/model.py#L284-L303)
3. Implement the research-layout provider, reset-and-replay check, and branch recorder. Perturb four smooth command directions, the two horizontal axes of each arm. Measure the block and pad in the same frame. Count every controller command used to reach, replay, or perturb an anchor.
4. Run the 24-layout oracle pilot defined in the plan. Its outcome determines whether to train the forward-effect and direct-Jacobian comparators. A later experiment moves the same correction into one penultimate flow-sampler update.

## Repository map

| File | What to use it for |
| --- | --- |
| [research_plan.md](research_plan.md) | Evidence-to-design table, source audits, equations, pseudocode, proposed code changes, experiments, and go/no-go decisions |
| [contracts.pyi](src/vpp2_effects/contracts.pyi) | Type-level boundary between the video model, action generator, goal estimator, expert, and controller |
| [push_t_pilot.toml](configs/push_t_pilot.toml) | Frozen pilot defaults, oracle decision rule, split policy, and accounting |
| [branch_record.schema.json](schemas/branch_record.schema.json) | Required evidence from each branch, including failures and costs |
| [upstreams.toml](configs/upstreams.toml) | Source and checkpoint revisions, hashes, dependencies, and release terms |

Use independently generated research layouts for fitting and tuning. Reserve the released RoboDojo layouts for fixed-system reproduction. The task-specific privileged pilot and a deployable RGB-only policy evaluation answer different questions. [RoboDojo evaluation protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en)
