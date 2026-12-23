#!/usr/bin/env python3
"""Compact, GPU-friendly TTT-KVB-style behavior cloning on a LeRobot v2 dataset.

This is a research prototype inspired by RoboTTT, not the original GR00T N1.7
RoboTTT implementation. It consumes per-episode parquet files and per-camera MP4s.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def natural_episode_number(path: Path) -> int:
    match = re.search(r"episode_(\d+)", path.stem)
    return int(match.group(1)) if match else 0


def ordered_image_keys(features: dict) -> List[str]:
    keys = [k for k in features if k.startswith("observation.images.")]
    order = {"top": 0, "left": 1, "right": 2, "bottom": 3}
    keys.sort(key=lambda k: (order.get(k.rsplit(".", 1)[-1], 99), k))
    if not keys:
        raise RuntimeError("No observation.images.* camera features found in meta/info.json")
    return keys


class LeRobotSequenceDataset(Dataset):
    def __init__(
        self,
        root: Path,
        episode_files: List[Path],
        camera_keys: List[str],
        seq_len: int,
        image_width: int,
        image_height: int,
        samples_per_episode: int = 8,
    ):
        self.root = root
        self.episode_files = episode_files
        self.camera_keys = camera_keys
        self.seq_len = seq_len
        self.image_width = image_width
        self.image_height = image_height
        self.samples_per_episode = samples_per_episode
        self.episodes: List[Dict] = []

        video_root = root / "videos"
        sibling_video_root = (
            Path.cwd()
            / "dataset/yam_fruit_basket/lerobot/yam_tabletop_v1/fruit_basket/videos"
        )
        if (
            not video_root.exists()
            or next(video_root.rglob("episode_*.mp4"), None) is None
        ) and sibling_video_root.exists():
            video_root = sibling_video_root

        print(f"Video root: {video_root}", flush=True)
        for parquet_file in episode_files:
            table = pq.read_table(parquet_file)
            columns = set(table.column_names)
            if "observation.state" not in columns or "action" not in columns:
                raise RuntimeError(
                    f"{parquet_file} must contain observation.state and action; "
                    f"found columns: {sorted(columns)}"
                )

            states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if states.ndim != 2 or actions.ndim != 2:
                raise RuntimeError(f"Unexpected state/action shapes in {parquet_file}: {states.shape}, {actions.shape}")
            if len(states) != len(actions):
                raise RuntimeError(f"State/action row mismatch in {parquet_file}")

            if "frame_index" in columns:
                frame_indices = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
                sort_idx = np.argsort(frame_indices)
                frame_indices = frame_indices[sort_idx]
                states = states[sort_idx]
                actions = actions[sort_idx]
            else:
                frame_indices = np.arange(len(states), dtype=np.int64)

            stem = parquet_file.stem
            camera_paths = {}
            candidates = list(video_root.rglob(f"{stem}.mp4")) if video_root.exists() else []
            for key in camera_keys:
                matches = [p for p in candidates if key in p.as_posix()]
                if not matches:
                    suffix = key.rsplit(".", 1)[-1]
                    matches = [p for p in candidates if p.parent.name.endswith(suffix)]
                if matches:
                    camera_paths[key] = matches[0]

            missing = [k for k in camera_keys if k not in camera_paths]
            if missing:
                raise FileNotFoundError(
                    f"Missing video(s) for {stem}: {missing}. Expected files under "
                    f"{video_root}/chunk-*/<camera-key>/{stem}.mp4"
                )

            self.episodes.append({
                "file": parquet_file,
                "states": states,
                "actions": actions,
                "frame_indices": frame_indices,
                "videos": camera_paths,
            })

        if not self.episodes:
            raise RuntimeError(f"No episodes loaded from {root}")

    def __len__(self) -> int:
        return len(self.episodes) * self.samples_per_episode

    def __getitem__(self, index: int):
        ep = self.episodes[index % len(self.episodes)]
        n = len(ep["states"])
        if n < self.seq_len:
            raise RuntimeError(f"Episode {ep['file'].name} has only {n} rows, shorter than seq_len={self.seq_len}")
        start = random.randint(0, n - self.seq_len)
        end = start + self.seq_len
        frame_ids = ep["frame_indices"][start:end]

        camera_frames = []
        for key in self.camera_keys:
            cap = cv2.VideoCapture(str(ep["videos"][key]))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {ep['videos'][key]}")
            frames = []
            previous = None
            for frame_id in frame_ids:
                if previous is None or int(frame_id) != previous + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
                ok, frame = cap.read()
                if not ok:
                    cap.release()
                    raise RuntimeError(
                        f"Video ended/unreadable at frame {frame_id}: {ep['videos'][key]}"
                    )
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.image_width, self.image_height), interpolation=cv2.INTER_AREA)
                frames.append(frame)
                previous = int(frame_id)
            cap.release()
            camera_frames.append(np.stack(frames, axis=0))  # T,H,W,3

        # Concatenate RGB channels from each camera: T,H,W,(3*num_cameras).
        images = np.concatenate(camera_frames, axis=-1)
        images = np.transpose(images, (0, 3, 1, 2)).copy()  # T,C,H,W
        states = ep["states"][start:end].copy()
        actions = ep["actions"][start:end].copy()
        return (
            torch.from_numpy(images),
            torch.from_numpy(states),
            torch.from_numpy(actions),
        )


class TTTKVBLayer(nn.Module):
    """Small fast MLP updated online by a differentiable key-value binding loss."""
    def __init__(self, dim: int, hidden: int = 64, inner_lr: float = 1.0):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.w1_init = nn.Parameter(torch.empty(dim, hidden))
        self.b1_init = nn.Parameter(torch.zeros(hidden))
        self.w2_init = nn.Parameter(torch.empty(hidden, dim))
        self.b2_init = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.w1_init)
        nn.init.xavier_uniform_(self.w2_init)
        self.log_inner_lr = nn.Parameter(torch.tensor(math.log(inner_lr), dtype=torch.float32))
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B,T,D]. Fast weights are separate for each sequence in the batch.
        batch, steps, dim = tokens.shape
        w1 = self.w1_init.unsqueeze(0).expand(batch, -1, -1).clone()
        b1 = self.b1_init.unsqueeze(0).expand(batch, -1).clone()
        w2 = self.w2_init.unsqueeze(0).expand(batch, -1, -1).clone()
        b2 = self.b2_init.unsqueeze(0).expand(batch, -1).clone()
        lr = self.log_inner_lr.exp().clamp(1e-4, 5.0)
        outputs = []

        for t in range(steps):
            x = tokens[:, t]
            key = F.normalize(self.to_k(x), dim=-1)
            value = F.normalize(self.to_v(x), dim=-1)
            query = F.normalize(self.to_q(x), dim=-1)

            # Inner-loop objective: bind the current key to its value.
            pre = torch.bmm(key.unsqueeze(1), w1).squeeze(1) + b1
            hidden = F.relu(pre)
            prediction = torch.bmm(hidden.unsqueeze(1), w2).squeeze(1) + b2
            error = prediction - value

            # Analytic SGD gradients for 0.5 * mean((prediction-value)^2).
            scale = 1.0 / float(dim)
            grad_w2 = hidden.unsqueeze(2) * error.unsqueeze(1) * scale
            grad_b2 = error * scale
            grad_hidden = torch.bmm(error.unsqueeze(1), w2.transpose(1, 2)).squeeze(1) * scale
            grad_pre = grad_hidden * (pre > 0).to(grad_hidden.dtype)
            grad_w1 = key.unsqueeze(2) * grad_pre.unsqueeze(1)
            grad_b1 = grad_pre

            # Differentiable fast-weight update; outer action loss meta-trains W0 and projections.
            w1 = w1 - lr * grad_w1
            b1 = b1 - lr * grad_b1
            w2 = w2 - lr * grad_w2
            b2 = b2 - lr * grad_b2

            q_hidden = F.relu(torch.bmm(query.unsqueeze(1), w1).squeeze(1) + b1)
            retrieved = torch.bmm(q_hidden.unsqueeze(1), w2).squeeze(1) + b2
            outputs.append(x + torch.tanh(self.gate) * retrieved)

        return torch.stack(outputs, dim=1)


class RoboTTTPolicy(nn.Module):
    def __init__(self, image_channels: int, state_dim: int, action_dim: int, token_dim: int = 128):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(image_channels, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(96, token_dim), nn.GELU(),
        )
        self.proprio = nn.Sequential(nn.Linear(state_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(token_dim + 64, token_dim), nn.LayerNorm(token_dim), nn.GELU())
        self.ttt = TTTKVBLayer(token_dim, hidden=64, inner_lr=1.0)
        self.action_head = nn.Sequential(
            nn.Linear(token_dim, 256), nn.GELU(),
            nn.Linear(256, 128), nn.GELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        # images [B,T,C,H,W], states [B,T,state_dim]
        b, t, c, h, w = images.shape
        visual = self.visual(images.reshape(b * t, c, h, w)).reshape(b, t, -1)
        proprio = self.proprio(states)
        tokens = self.fuse(torch.cat([visual, proprio], dim=-1))
        tokens = self.ttt(tokens)
        return self.action_head(tokens)


def load_episodes(root: Path) -> Tuple[List[Path], List[str], dict]:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Cannot find {info_path}; --data-dir must point to fruit_basket/")
    info = json.loads(info_path.read_text())
    camera_keys = ordered_image_keys(info["features"])
    parquet_files = sorted((root / "data").glob("chunk-*/*.parquet"), key=natural_episode_number)
    if not parquet_files:
        parquet_files = sorted((root / "data").rglob("*.parquet"), key=natural_episode_number)
    if not parquet_files:
        raise FileNotFoundError(f"No episode parquet files under {root / 'data'}")
    return parquet_files, camera_keys, info


def compute_norm_stats(episodes: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    states = np.concatenate([ep["states"] for ep in episodes], axis=0)
    actions = np.concatenate([ep["actions"] for ep in episodes], axis=0)
    s_mean = states.mean(axis=0).astype(np.float32)
    s_std = states.std(axis=0).astype(np.float32)
    a_mean = actions.mean(axis=0).astype(np.float32)
    a_std = actions.std(axis=0).astype(np.float32)
    s_std = np.maximum(s_std, 1e-4)
    a_std = np.maximum(a_std, 1e-4)
    return tuple(torch.from_numpy(x) for x in (s_mean, s_std, a_mean, a_std))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/lerobot/yam_tabletop_v1/fruit_basket"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/robotttt_fruit_basket"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=96)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.data_dir.expanduser().resolve()
    parquet_files, camera_keys, info = load_episodes(root)

    # Episode-level split prevents frames from the same trajectory leaking into validation.
    indices = np.random.permutation(len(parquet_files))
    n_val = max(1, int(round(0.1 * len(indices)))) if len(indices) > 10 else 1
    train_files = [parquet_files[i] for i in indices[n_val:]]
    val_files = [parquet_files[i] for i in indices[:n_val]]

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset: {root}")
    print(f"Episodes: {len(parquet_files)} total | {len(train_files)} train | {len(val_files)} held out")
    print(f"Cameras: {camera_keys}")
    print(f"FPS: {info.get('fps', 'unknown')} | robot: {info.get('robot_type', 'unknown')}")

    train_ds = LeRobotSequenceDataset(
        root, train_files, camera_keys, args.seq_len, args.image_width, args.image_height,
    )
    val_ds = LeRobotSequenceDataset(
        root, val_files, camera_keys, args.seq_len, args.image_width, args.image_height,
        samples_per_episode=2,
    )
    s_mean, s_std, a_mean, a_std = compute_norm_stats(train_ds.episodes)
    s_mean_d, s_std_d = s_mean.to(device), s_std.to(device)
    a_mean_d, a_std_d = a_mean.to(device), a_std.to(device)

    image_channels = 3 * len(camera_keys)
    state_dim = int(train_ds.episodes[0]["states"].shape[-1])
    action_dim = int(train_ds.episodes[0]["actions"].shape[-1])
    if state_dim != 14 or action_dim != 14:
        print(f"WARNING: expected 14D YAM state/action, got {state_dim}D/{action_dim}D")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = RoboTTTPolicy(image_channels, state_dim, action_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for images, states, actions in val_loader:
                images = images.to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
                states = (states.to(device=device, dtype=torch.float32) - s_mean_d) / s_std_d
                actions = (actions.to(device=device, dtype=torch.float32) - a_mean_d) / a_std_d
                pred = model(images, states)
                losses.append(F.mse_loss(pred, actions).item())
        model.train()
        return float(np.mean(losses)) if losses else float("nan")

    model.train()
    step = 0
    running = 0.0
    start_time = time.time()
    while step < args.steps:
        for images, states, actions in train_loader:
            images = images.to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
            states = (states.to(device=device, dtype=torch.float32, non_blocking=True) - s_mean_d) / s_std_d
            actions = (actions.to(device=device, dtype=torch.float32, non_blocking=True) - a_mean_d) / a_std_d

            pred = model(images, states)
            loss = F.mse_loss(pred, actions)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            running += float(loss.detach())
            if step == 1 or step % 25 == 0 or step == args.steps:
                avg = running / (25 if step % 25 == 0 else max(1, step % 25))
                elapsed = time.time() - start_time
                print(f"step {step:5d}/{args.steps} | train_mse {avg:.5f} | "
                      f"lr {optimizer.param_groups[0]['lr']:.2e} | {elapsed/60:.1f} min", flush=True)
                running = 0.0

            if step % args.save_every == 0 or step == args.steps:
                val_loss = evaluate()
                checkpoint = {
                    "model": model.state_dict(),
                    "state_mean": s_mean,
                    "state_std": s_std,
                    "action_mean": a_mean,
                    "action_std": a_std,
                    "camera_keys": camera_keys,
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "image_width": args.image_width,
                    "image_height": args.image_height,
                    "token_dim": 128,
                    "step": step,
                    "val_mse": val_loss,
                    "config": vars(args) | {"data_dir": str(args.data_dir), "out_dir": str(args.out_dir)},
                }
                torch.save(checkpoint, args.out_dir / "last.pt")
                print(f"  heldout_mse {val_loss:.5f} | saved {args.out_dir / 'last.pt'}", flush=True)
            if step >= args.steps:
                break

    print(f"Training complete. Checkpoint: {args.out_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
