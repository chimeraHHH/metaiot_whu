"""
Train SmolVLA with radar cross-attention injection into Action Expert.

Supports:
  --mode full      : inject into ALL cross-attention layers (Phase 2)
  --mode selective : inject into top-3 redundant layers only (Phase 3)
  --mode freeze    : selective injection with frozen radar layers (Phase 4)

Usage:
    python scripts/train_radar_injection.py \
        --model_path /path/to/smolvla_base \
        --dataset_path /path/to/mujoco_fixed_no_wrist_v5 \
        --output_dir results/radar_full \
        --mode full \
        --steps 40000 \
        --batch_size 8
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--mode", type=str, default="full", choices=["full", "selective", "freeze"])
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--save_freq", type=int, default=10000)
    parser.add_argument("--log_freq", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--radar_dim", type=int, default=256)
    parser.add_argument("--radar_tokens", type=int, default=16)
    parser.add_argument("--selective_layers", type=str, default="13,11,9",
                        help="Comma-separated layer indices for selective/freeze mode")
    parser.add_argument("--radar_key", type=str, default="observation.images.radar")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--save_full_model", action="store_true",
                        help="Save full model state_dict (for offline evaluation)")
    return parser.parse_args()


def get_inject_layers(args, num_expert_layers, self_attn_every_n):
    if args.mode == "full":
        return [i for i in range(num_expert_layers) if i % self_attn_every_n != 0]
    else:
        return [int(x) for x in args.selective_layers.split(",")]


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.025):
    import math

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr_ratio, 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def collate_fn(batch):
    collated = {}
    keys = batch[0].keys()
    for key in keys:
        values = [b[key] for b in batch]
        if isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values)
        else:
            collated[key] = values
    return collated


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    torch.manual_seed(args.seed)

    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Loading SmolVLA from {args.model_path} ...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.model_path)
    policy.eval()

    # The NLOS Piper dataset is 7-DOF. The base SmolVLA checkpoint is 6-DOF,
    # so patch the config before dataset/preprocessor setup and before loss
    # slicing. Otherwise the gripper action is silently dropped from training.
    from lerobot.policies.smolvla.configuration_smolvla import PolicyFeature, FeatureType
    policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(7,))
    policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    print("Patched policy config: state_dim=7, action_dim=7")

    expert_dim = policy.model.vlm_with_expert.expert_hidden_size
    num_expert_layers = policy.model.vlm_with_expert.num_expert_layers
    self_attn_every_n = policy.model.vlm_with_expert.self_attn_every_n_layers
    inject_layers = get_inject_layers(args, num_expert_layers, self_attn_every_n)

    print(f"Mode: {args.mode}")
    print(f"Expert dim: {expert_dim}, Layers: {num_expert_layers}")
    print(f"Injection layers: {inject_layers}")

    from src.radar_smolvla import RadarSmolVLA
    radar_model = RadarSmolVLA(
        policy=policy,
        inject_layers=inject_layers,
        radar_dim=args.radar_dim,
        radar_tokens=args.radar_tokens,
    )
    radar_model.to(args.device)

    # Freeze vision encoder
    for p in policy.model.vlm_with_expert.get_vlm_model().vision_model.parameters():
        p.requires_grad = False

    if args.mode == "freeze":
        print("Freeze mode: freezing radar encoder and injector")
        for p in radar_model.radar_encoder.parameters():
            p.requires_grad = False
        for p in radar_model.radar_injector.parameters():
            p.requires_grad = False

    trainable_params = [p for p in radar_model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in radar_model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_count:,} ({100*trainable_count/total_params:.1f}%)")

    radar_params = sum(p.numel() for p in radar_model.radar_encoder.parameters())
    inject_params = sum(p.numel() for p in radar_model.radar_injector.parameters())
    print(f"  Radar encoder: {radar_params:,}")
    print(f"  Radar injector: {inject_params:,}")

    print(f"\nLoading dataset from {args.dataset_path} ...")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    ds_meta = LeRobotDatasetMetadata(repo_id="local", root=args.dataset_path)
    delta_timestamps = resolve_delta_timestamps(policy.config, ds_meta)
    print(f"Delta timestamps keys: {list(delta_timestamps.keys()) if delta_timestamps else None}")

    dataset = LeRobotDataset(repo_id="local", root=args.dataset_path, delta_timestamps=delta_timestamps)
    print(f"Dataset: {len(dataset)} frames")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=1e-10,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.steps)

    start_step = 0
    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=args.device)
        radar_model.radar_encoder.load_state_dict(ckpt["radar_encoder"])
        radar_model.radar_injector.load_state_dict(ckpt["radar_injector"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_step = ckpt["step"]
            print(f"Resumed at step {start_step}")
        else:
            print(f"Loaded model weights only (no optimizer state)")

    rename_map = {}
    info_path = os.path.join(args.dataset_path, "meta", "info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        features = info.get("features", {})
        img_keys = sorted([k for k in features if k.startswith("observation.images.") and k != args.radar_key])
        camera_targets = ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"]
        for i, src_key in enumerate(img_keys):
            if i < len(camera_targets) and src_key != camera_targets[i]:
                rename_map[src_key] = camera_targets[i]
        # Map radar to next available camera slot so VLM processes it too
        # (RadarSmolVLA reads radar BEFORE rename, so both paths get the data)
        next_cam_idx = len(img_keys)
        if args.radar_key in features and next_cam_idx < len(camera_targets):
            rename_map[args.radar_key] = camera_targets[next_cam_idx]
    print(f"Image rename map: {rename_map}")

    from lerobot.policies.factory import make_pre_post_processors
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=args.model_path,
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "rename_observations_processor": {"rename_map": rename_map},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        },
    )

    print(f"\n{'='*60}")
    print(f"Starting training: {args.steps} steps, batch_size={args.batch_size}")
    print(f"{'='*60}\n")

    radar_model.train()
    policy.model.vlm_with_expert.get_vlm_model().vision_model.eval()

    data_iter = iter(dataloader)
    log_losses = []
    t0 = time.time()

    for step in range(start_step, args.steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        gpu_batch = preprocessor(batch)

        radar_img = gpu_batch.get("observation.images.camera3")
        if radar_img is not None and radar_img.dim() == 5:
            radar_img = radar_img[:, -1]

        radar_model.encode_radar(radar_img)
        loss, loss_dict = radar_model.forward(gpu_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
        optimizer.step()
        scheduler.step()

        log_losses.append(loss.item())

        if (step + 1) % args.log_freq == 0:
            avg_loss = sum(log_losses[-args.log_freq:]) / len(log_losses[-args.log_freq:])
            elapsed = time.time() - t0
            steps_per_sec = (step + 1 - start_step) / elapsed
            gates = radar_model.get_gate_values()
            gate_str = " ".join([f"L{k}:{v:.3f}" for k, v in sorted(gates.items())])
            print(f"Step {step+1}/{args.steps} | loss={avg_loss:.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"{steps_per_sec:.2f} step/s | gates: {gate_str}")

        if (step + 1) % args.save_freq == 0:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint_{step+1:06d}")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({
                "step": step + 1,
                "radar_encoder": radar_model.radar_encoder.state_dict(),
                "radar_injector": radar_model.radar_injector.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "inject_layers": inject_layers,
                "args": vars(args),
                "gate_values": radar_model.get_gate_values(),
            }, os.path.join(ckpt_dir, "radar_checkpoint.pt"))

            with open(os.path.join(ckpt_dir, "training_log.json"), "w") as f:
                json.dump({
                    "step": step + 1,
                    "avg_loss": avg_loss,
                    "gate_values": radar_model.get_gate_values(),
                    "lr": scheduler.get_last_lr()[0],
                }, f, indent=2)

            print(f"  Checkpoint saved to {ckpt_dir}")

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    save_dict = {
        "step": args.steps,
        "radar_encoder": radar_model.radar_encoder.state_dict(),
        "radar_injector": radar_model.radar_injector.state_dict(),
        "inject_layers": inject_layers,
        "args": vars(args),
        "gate_values": radar_model.get_gate_values(),
    }
    if args.save_full_model:
        save_dict["model_state"] = policy.state_dict()
        print(f"  Saving full model state (for offline evaluation)")
    torch.save(save_dict, os.path.join(final_dir, "radar_checkpoint.pt"))

    all_losses = log_losses
    with open(os.path.join(args.output_dir, "loss_history.json"), "w") as f:
        json.dump(all_losses, f)

    print(f"\nTraining complete. Final loss: {sum(all_losses[-100:])/len(all_losses[-100:]):.4f}")
    print(f"Gate values: {radar_model.get_gate_values()}")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
