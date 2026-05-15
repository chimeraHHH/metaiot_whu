"""
VLA Grasp Server for Ablation Experiments.

Supports three model types for the NLOS grasping evaluation:
  1. radar_as_camera  - Wang Ning's SmolVLARadarPolicy (duplicates SigLIP for radar)
  2. full_injection   - Our RadarSmolVLA with all cross-attention layers
  3. selective        - Our RadarSmolVLA with selective layers [13,11,9]

Usage:
    # Radar-as-camera (Wang Ning's approach)
    python scripts/vla_grasp_server_ablation.py \
        --model-type radar_as_camera \
        --model-path <path-to-smolvla-radar-checkpoint> \
        --zmq-bind tcp://*:5556

    # Full injection (ours)
    python scripts/vla_grasp_server_ablation.py \
        --model-type full_injection \
        --base-model-path fine_tune_model/smolvla_base \
        --radar-checkpoint <path-to-radar-checkpoint.pt> \
        --zmq-bind tcp://*:5557

    # Selective injection (ours)
    python scripts/vla_grasp_server_ablation.py \
        --model-type selective \
        --base-model-path fine_tune_model/smolvla_base \
        --radar-checkpoint <path-to-radar-checkpoint.pt> \
        --zmq-bind tcp://*:5558
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import numpy as np
import zmq

# Add parent directory to path for our custom modules
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def parse_args():
    parser = argparse.ArgumentParser(description="VLA Grasp Server for Ablation Experiments")
    parser.add_argument("--model-type", required=True,
                        choices=["radar_as_camera", "full_injection", "selective"],
                        help="Which ablation model to load")
    parser.add_argument("--model-path", default=None,
                        help="Path to SmolVLARadarPolicy checkpoint (radar_as_camera mode)")
    parser.add_argument("--base-model-path", default=None,
                        help="Path to SmolVLA base model weights (injection modes)")
    parser.add_argument("--eval-config-path", default=None,
                        help="Path to eval config dir with 7-DOF preprocessor (injection modes). "
                             "If not set, uses --base-model-path.")
    parser.add_argument("--radar-checkpoint", default=None,
                        help="Path to radar_checkpoint.pt (injection modes)")
    parser.add_argument("--zmq-bind", default="tcp://*:5556")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_radar_as_camera(args, device):
    """Load Wang Ning's SmolVLARadarPolicy."""
    from lerobot.policies.smolvla.modeling_smolvla_radar import SmolVLARadarPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print(f"Loading SmolVLARadarPolicy from {args.model_path}")
    policy = SmolVLARadarPolicy.from_pretrained(args.model_path, device=device)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        args.model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocess, postprocess


def load_injection_model(args, device, mode):
    """Load our RadarSmolVLA with injection checkpoint."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from src.radar_smolvla import RadarSmolVLA

    print(f"Loading SmolVLA base from {args.base_model_path}")
    policy = SmolVLAPolicy.from_pretrained(args.base_model_path)
    policy.eval()

    # Patch config to output 7-DOF actions for NLOS Piper robot
    # The model works internally in max_action_dim=32 space, so it CAN predict
    # 7 dims — we just need to change the output slicing from 6 to 7
    from lerobot.policies.smolvla.configuration_smolvla import PolicyFeature, FeatureType
    policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(7,))
    policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    print(f"Patched policy config: state_dim=7, action_dim=7")

    # Load radar checkpoint to get injection layer info
    print(f"Loading radar checkpoint from {args.radar_checkpoint}")
    ckpt = torch.load(args.radar_checkpoint, map_location=device, weights_only=False)

    inject_layers = ckpt.get("inject_layers", None)
    ckpt_args = ckpt.get("args", {})
    radar_dim = ckpt_args.get("radar_dim", 256)
    radar_tokens = ckpt_args.get("radar_tokens", 16)

    if inject_layers is None:
        if mode == "selective":
            inject_layers = [13, 11, 9]
        else:
            expert_dim = policy.model.vlm_with_expert.expert_hidden_size
            num_expert_layers = policy.model.vlm_with_expert.num_expert_layers
            self_attn_every_n = policy.model.vlm_with_expert.self_attn_every_n_layers
            inject_layers = [i for i in range(num_expert_layers) if i % self_attn_every_n != 0]

    print(f"Mode: {mode}, Injection layers: {inject_layers}")

    radar_model = RadarSmolVLA(
        policy=policy,
        inject_layers=inject_layers,
        radar_dim=radar_dim,
        radar_tokens=radar_tokens,
    )

    # Load full model state if available (includes fine-tuned action expert weights)
    if "model_state" in ckpt:
        print("Loading full model state (includes fine-tuned action expert)")
        policy.load_state_dict(ckpt["model_state"])
    else:
        print("WARNING: No model_state in checkpoint, using original base model weights")

    # Load radar encoder and injector weights
    radar_model.radar_encoder.load_state_dict(ckpt["radar_encoder"])
    radar_model.radar_injector.load_state_dict(ckpt["radar_injector"])
    radar_model.to(device)
    radar_model.eval()

    gate_values = radar_model.get_gate_values()
    print(f"Gate values: {gate_values}")

    # Use eval-config-path for preprocessor/postprocessor if provided
    # This allows using 7-DOF NLOS normalization stats with smolvla_base weights
    pp_path = args.eval_config_path or args.base_model_path
    if args.eval_config_path:
        print(f"Using eval preprocessor from {pp_path} (overrides base model's 6-DOF config)")

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        pp_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    return radar_model, policy, preprocess, postprocess


def preprocess_image(img):
    """Convert numpy image [C, H, W] float32 to tensor."""
    return torch.from_numpy(img)


def make_language_tokens(policy, task, device):
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    tokens = tokenizer(
        task,
        return_tensors="pt",
        padding="max_length",
        max_length=policy.config.tokenizer_max_length,
        truncation=True,
    )
    return {
        "observation.language.tokens": tokens["input_ids"].to(device),
        "observation.language.attention_mask": tokens["attention_mask"].bool().to(device),
    }


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    debug_actions = int(os.environ.get("DEBUG_ACTIONS", "0"))
    debug_action_count = 0
    injection_raw_io = os.environ.get("INJECTION_RAW_IO", "0") == "1"
    injection_task = os.environ.get("INJECTION_TASK", "pick up the object")

    if args.model_type == "radar_as_camera":
        assert args.model_path, "--model-path required for radar_as_camera"
        policy, preprocess, postprocess = load_radar_as_camera(args, device)
        radar_model = None
    else:
        assert args.base_model_path, "--base-model-path required for injection modes"
        assert args.radar_checkpoint, "--radar-checkpoint required for injection modes"
        radar_model, policy, preprocess, postprocess = load_injection_model(
            args, device, args.model_type
        )

    print(f"Policy loaded successfully! Model type: {args.model_type}")

    # ZMQ server
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(args.zmq_bind)
    print(f"Server listening on {args.zmq_bind} ...")

    with torch.inference_mode():
        while True:
            msg = socket.recv_pyobj()
            command = msg.get("command")

            if command == "reset":
                policy.reset()
                print("Policy reset.")
                socket.send_pyobj({"status": "ok"})

            elif command == "predict":
                required = ["top_img", "agent_img", "radar_img", "state", "task"]
                missing = [f for f in required if f not in msg or msg[f] is None]
                if missing:
                    socket.send_pyobj({"error": f"Missing fields: {missing}"})
                    continue

                if args.model_type == "radar_as_camera":
                    # Wang Ning's approach: radar goes through duplicated SigLIP
                    # SmolVLARadarPolicy uses original image key names
                    frame = {
                        "observation.images.top_view": torch.from_numpy(msg["top_img"]).to(device),
                        "observation.images.agent_view": torch.from_numpy(msg["agent_img"]).to(device),
                        "observation.images.radar": torch.from_numpy(msg["radar_img"]).to(device),
                        "observation.state": torch.tensor(msg["state"], dtype=torch.float32, device=device),
                        "task": msg["task"],
                    }
                else:
                    agent_img = torch.from_numpy(msg["agent_img"]).to(device)
                    top_img = torch.from_numpy(msg["top_img"]).to(device)
                    radar_frame = torch.from_numpy(msg["radar_img"]).to(device)
                    state = torch.tensor(msg["state"], dtype=torch.float32, device=device)

                    # Radar goes through CNN encoder + cross-attention injection
                    radar_img = radar_frame.unsqueeze(0)
                    radar_model.encode_radar(radar_img.float())

                    if injection_raw_io:
                        # Match train_radar_injection.py exactly: raw state/action scale,
                        # images in [0,1], camera rename map already applied, and no
                        # LeRobot normalizer/unnormalizer around the policy call.
                        batch = {
                            "observation.images.camera1": agent_img.unsqueeze(0),
                            "observation.images.camera2": top_img.unsqueeze(0),
                            "observation.images.camera3": radar_frame.unsqueeze(0),
                            "observation.state": state.unsqueeze(0),
                        }
                        batch.update(make_language_tokens(policy, injection_task, device))
                        pred_action = policy.select_action(batch)
                    else:
                        # Match train_radar_injection.py rename_map:
                        # agent_view -> camera1, top_view -> camera2, radar -> camera3.
                        # Radar is also encoded above for cross-attention injection.
                        frame = {
                            "observation.images.camera1": agent_img,
                            "observation.images.camera2": top_img,
                            "observation.images.camera3": radar_frame,
                            "observation.state": state,
                            "task": msg["task"],
                        }
                        batch = preprocess(frame)
                        pred_action = policy.select_action(batch)
                        pred_action = postprocess(pred_action)

                if args.model_type == "radar_as_camera":
                    batch = preprocess(frame)
                    pred_action = policy.select_action(batch)
                    pred_action = postprocess(pred_action)

                next_action = pred_action[0].cpu().numpy()
                if debug_action_count < debug_actions:
                    debug_action_count += 1
                    print(
                        f"DEBUG_ACTION {debug_action_count} "
                        f"type={args.model_type} shape={next_action.shape} "
                        f"min={float(next_action.min()):.6f} max={float(next_action.max()):.6f} "
                        f"values={next_action.tolist()}",
                        flush=True,
                    )
                socket.send_pyobj(next_action)
            else:
                socket.send_pyobj({"error": f"Unknown command: {command}"})


if __name__ == "__main__":
    main()
