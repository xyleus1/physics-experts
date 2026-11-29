"""Fit one cp1000 corrective-imitation arm on native paired-replay training layouts."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import ARMS, PhysicsAdapter, save_policy_adapter
from .training_data import EFFECT_SCALE, load_training_data


def add_arguments(parser):
    parser.add_argument(
        "--run", required=True, type=Path, help="Collector output containing train layouts"
    )
    parser.add_argument(
        "--pilot-run",
        required=True,
        type=Path,
        help="Completed native 24-layout control-authority pilot",
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination adapter checkpoint")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="Verified cp1000 checkpoint directory"
    )
    parser.add_argument(
        "--wan-root", required=True, type=Path, help="Pinned Wan encoder/tokenizer assets"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--budget",
        type=int,
        choices=(25000, 100000, 400000),
        help="Cumulative interaction rung. The training allocation is 70%%.",
    )


def set_input_statistics(adapter, anchors):
    if adapter.arm != "physics":
        return
    commands = np.concatenate([branch.commands for anchor in anchors for branch in anchor.branches])
    states = np.stack([anchor.state for anchor in anchors])
    for values, mean, scale in (
        (commands, adapter.command_mean, adapter.command_scale),
        (states, adapter.state_mean, adapter.state_scale),
    ):
        mean.copy_(torch.as_tensor(values.mean(axis=0), device=mean.device))
        scale.copy_(torch.as_tensor(values.std(axis=0).clip(1e-3), device=mean.device))


def effect_objective(predicted, measured, pairs):
    """Use periodic yaw in the endpoint and paired differences."""
    scales = predicted.new_tensor(EFFECT_SCALE)

    def error(prediction, target):
        delta = prediction * scales - target
        angle = torch.atan2(delta[:, 2].sin(), delta[:, 2].cos())
        scaled = torch.cat((delta[:, :2], angle[:, None]), dim=1) / scales
        return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))

    loss = error(predicted, measured)
    if pairs:
        plus, minus = torch.as_tensor(pairs, device=predicted.device).T
        loss = loss + error(predicted[plus] - predicted[minus], measured[plus] - measured[minus])
    return loss


def action_objective(adapter, policy, anchor, data, encoded):
    """Reuse the stock normalized velocity objective with the measured prefix supervision mask."""
    model = policy.model
    with torch.no_grad():
        cache = policy.prepare_training_cache_from_frames(
            data["cp_image"],
            data["cp_history"],
            anchor.state,
            str(data["instruction"].item()),
            action_seed=int(data["action_seed"].item()),
            video_seed=int(data["video_seed"].item()),
        )
        clean = policy.normalize_action(anchor.winning_target).to(
            device=model.device, dtype=model.torch_dtype
        )
        if tuple(clean.shape) != (1, 32, 16):
            raise ValueError("The stock action codec must return normalized [1,32,16] commands")
        scheduler = model.train_action_scheduler
        noise = torch.randn_like(clean)
        t = scheduler.sample_training_t(batch_size=1, device=clean.device, dtype=clean.dtype)
        noisy = scheduler.add_noise(clean, noise, t)
        target = scheduler.training_target(clean, noise, t)
    bias = adapter.project_action_tokens(encoded) if adapter.uses_rgb else None
    prediction = model.predict_action_noise_with_cache(
        latents_action=noisy, timestep_action=t, physics_token_bias=bias, **cache
    )
    prefix_loss = F.mse_loss(prediction[:, :16].float(), target[:, :16].float())
    return prefix_loss * scheduler.training_weight(t).mean()


def fit(policy, adapter, anchors, *, epochs, lr, seed, device):
    if epochs < 1 or not 0 < lr < float("inf"):
        raise ValueError("epochs and learning rate must be positive")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy.model.eval().requires_grad_(False)
    adapter.to(device).train()
    adapter.install_action_head(policy.model.action_expert)
    set_input_statistics(adapter, anchors)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr)
    totals = {
        "epochs": epochs,
        "updates": 0,
        "flow_updates": 0,
        "effect_updates": 0,
        "train_layouts": len(anchors),
        "confirmed_layouts": sum(item.winning_target is not None for item in anchors),
    }
    totals["pair_contact_counts"] = {
        key: sum(a.pair_contact_counts[key] for a in anchors)
        for key in ("matched", "different", "unknown")
    }
    for _ in range(epochs):
        for index in rng.permutation(len(anchors)):
            anchor = anchors[index]
            if anchor.winning_target is None and adapter.arm != "physics":
                continue
            optimizer.zero_grad(set_to_none=True)
            with np.load(anchor.path, allow_pickle=False) as data:
                encoded = None
                if adapter.uses_rgb:
                    rgb = torch.as_tensor(data["rgb"], device=device)[None]
                    valid = torch.as_tensor(data["rgb_valid"], dtype=torch.bool, device=device)[
                        None
                    ]
                    encoded = adapter.encode_rgb(rgb, valid)
                loss = None
                if anchor.winning_target is not None:
                    loss = action_objective(adapter, policy, anchor, data, encoded)
                    totals["flow_updates"] += 1
                if adapter.arm == "physics":
                    commands = torch.as_tensor(
                        np.stack([b.commands for b in anchor.branches]), device=device
                    )
                    target = torch.as_tensor(
                        np.stack([b.effect for b in anchor.branches]), device=device
                    )
                    state = torch.as_tensor(anchor.state, device=device).expand(len(commands), -1)
                    predicted = adapter.predict_effect(
                        encoded.expand(len(commands), -1), state, commands
                    )
                    physics_loss = effect_objective(predicted, target, anchor.pairs)
                    loss = physics_loss if loss is None else loss + physics_loss
                    totals["effect_updates"] += 1
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite training loss for layout {anchor.layout_hash}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                totals["updates"] += 1
    return totals


def run(args):
    from .pilot import summarize
    from .validation import validate_run

    validate_run(args.pilot_run)
    pilot = summarize(args.pilot_run)
    if not pilot["passed"]:
        raise ValueError(f"Pilot did not establish repeatable control authority: {pilot}")
    validate_run(args.run)

    def layout_hashes(directory, split):
        records = (
            json.loads(path.read_text(encoding="utf8"))
            for path in directory.glob("layout-*/manifest.json")
        )
        return {entry["layout_hash"] for entry in records if entry["split"] == split}

    pilot_hashes = layout_hashes(args.pilot_run, "pilot")
    if pilot_hashes & layout_hashes(args.run, "train"):
        raise ValueError("Pilot and training layouts overlap")
    anchors, counts = load_training_data(args.run, budget=args.budget)
    from bagel_robotics.inference.assets import MANIFEST, verify_bundle, verify_wan
    from bagel_robotics.inference.policy import RoboDojoVPP2Policy

    bundle = args.bundle.expanduser().resolve()
    wan_root = args.wan_root.expanduser().resolve()
    verify_bundle(bundle)
    verify_wan(wan_root)
    policy = RoboDojoVPP2Policy(
        checkpoint_path=bundle / "action.pt",
        video_checkpoint_path=bundle / "video.pt",
        dataset_stats_path=bundle / "dataset_stats.json",
        wan_model_dir=wan_root,
        device=args.device,
    )
    torch.manual_seed(args.seed)
    adapter = PhysicsAdapter(
        action_hidden=policy.model.action_expert.head.in_features, arm=args.arm
    )
    summary = fit(
        policy, adapter, anchors, epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device
    )
    summary.update(counts)
    metadata = {
        **summary,
        "pilot": pilot,
        "pilot_layout_hashes": sorted(pilot_hashes),
        "arm": args.arm,
        "seed": args.seed,
        "lr": args.lr,
        "budget": args.budget,
        "checkpoint_identity": MANIFEST["checkpoint_identity"],
        "train_layout_hashes": sorted(anchor.layout_hash for anchor in anchors),
    }
    save_policy_adapter(adapter, args.output, metadata)
    print(json.dumps({**summary, "arm": args.arm, "output": str(args.output)}, indent=2))
    return summary
