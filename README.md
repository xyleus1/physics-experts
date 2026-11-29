# Physics Experts

Physics Experts adds a small camera-frame encoder to Bagel-Robotics-1 cp1000. At every replan the encoder sees four causal RGB observations from each of three cameras. Its 64-dimensional output conditions Bagel?s action tokens before denoising. Bagel generates one 32-command trajectory. Its released temporal ensemble sends the next 16 absolute dual-arm commands to RoboDojo.

Training uses paired simulator pushes from the same starting scene. A separate training head learns the measured object displacement, and a low-rank update to the action expert learns from independently confirmed improvements. The training head is omitted from the deployed checkpoint.

## Run the experiment

The [experiment guide](docs/physics-experts.md) covers installation, two-replan parity, generating layouts, pilot collection, training, and matched evaluation. The [research package](src/physics_experts) installs independently in the policy and simulator environments. The [CPU tests](physics_tests) exercise the policy boundary, collection, losses and accounting with fixtures.

The full [VPP2 source](https://github.com/roboterax/video-prediction-policy-2/tree/a103a1e1784d3e45014549a82238894d3ed85959) is the repository base. The canonical [Bagel source](vendor/bagel) supplies the cp1000 runtime. Both are pinned in the [upstream manifest](configs/physics/upstreams.toml). The [original research scaffold](https://github.com/xyleus1/physics-experts/tree/5490bccd1e7b07c2ed5d283d356adda264af3738) is preserved in Git history. See the [VPP2 source notices](THIRD_PARTY_NOTICES.md), [Bagel source notices](vendor/bagel/LICENSE), and [Bagel weight terms](vendor/bagel/WEIGHTS-LICENSE.md).

No task-success or sample-efficiency result is claimed in this repository.
