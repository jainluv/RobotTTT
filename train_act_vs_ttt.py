#!/usr/bin/env python3
"""Matched ACT vs compact TTT-KVB-style comparison on LeRobot YAM fruit_basket.

This is a research comparison, not the official NVIDIA RoboTTT implementation.
It uses a LeRobot v2 parquet/video loader, standard action-chunking ACT baseline,
and a small TTT-KVB-style history-conditioned policy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ep_num(p: Path) -> int:
    m = re.search(r"episode_(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def ordered_cameras(features: dict[str, Any]) -> list[str]:
    keys = [k for k in features if k.startswith("observation.images.")]
    rank = {"top": 0, "left": 1, "right": 2, "bottom": 3}
    keys.sort(key=lambda k: (rank.get(k.rsplit(".", 1)[-1], 99), k))
    if len(keys) < 2:
        raise RuntimeError(f"Expected multiple camera keys, found: {keys}")
    return keys


def find_video_index(root: Path, camera_keys: list[str]) -> dict[str, dict[str, Path]]:
    """Find videos in both data/ and dataset/ without requiring symlinks."""
    project = Path.cwd().resolve()
    search_roots = [root / "videos", project / "dataset", project / "data"]
    # Add common sibling layout explicitly; rglob on these small roots is cheap.
    search_roots += [project / "dataset/yam_fruit_basket/lerobot/yam_tabletop_v1/fruit_basket/videos"]
    index: dict[str, dict[str, Path]] = {}
    seen: set[str] = set()
    for base in search_roots:
        if not base.exists():
            continue
        for p in base.rglob("episode_*.mp4"):
            if "fruit_basket" not in p.parts:
                continue
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            episode = p.name
            per_cam = index.setdefault(episode, {})
            for camera in camera_keys:
                if camera in p.as_posix():
                    per_cam[camera] = p
    return index


def read_parquet_episode(path: Path) -> dict[str, Any]:
    table = pq.read_table(path)
    required = {"observation.state", "action"}
    if not required.issubset(table.column_names):
        raise RuntimeError(f"{path} missing columns {required - set(table.column_names)}")
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions):
        raise RuntimeError(f"Bad state/action shapes in {path}: {states.shape}, {actions.shape}")
    if "frame_index" in table.column_names:
        frame_ids = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
        order = np.argsort(frame_ids)
        states, actions, frame_ids = states[order], actions[order], frame_ids[order]
    else:
        frame_ids = np.arange(len(states), dtype=np.int64)
    return {"file": path, "states": states, "actions": actions, "frame_ids": frame_ids}


def decode_window(video_path: Path, frame_ids: np.ndarray, width: int, height: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")
    frames = []
    previous = None
    try:
        for frame_id in frame_ids:
            fid = int(frame_id)
            if previous is None or fid != previous + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {fid} from {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            previous = fid
    finally:
        cap.release()
    # [T,H,W,3]
    return np.stack(frames, axis=0)


class YAMChunkDataset(Dataset):
    def __init__(
        self,
        episodes: list[dict[str, Any]],
        video_paths: dict[str, dict[str, Path]],
        cameras: list[str],
        history_len: int,
        chunk_len: int,
        image_width: int,
        image_height: int,
        training: bool,
        windows_per_episode: int = 2,
        samples_per_episode: int = 32,
    ):
        self.episodes = episodes
        self.video_paths = video_paths
        self.cameras = cameras
        self.history_len = history_len
        self.chunk_len = chunk_len
        self.width = image_width
        self.height = image_height
        self.training = training
        self.samples_per_episode = samples_per_episode
        self.fixed_samples: list[tuple[int, int]] = []
        for ei, ep in enumerate(episodes):
            max_start = len(ep["states"]) - history_len - chunk_len + 2
            if max_start <= 0:
                continue
            if training:
                continue
            n_windows = min(windows_per_episode, max_start)
            starts = np.linspace(0, max_start - 1, num=n_windows, dtype=np.int64)
            self.fixed_samples.extend((ei, int(s)) for s in sorted(set(starts.tolist())))
        if not training and not self.fixed_samples:
            raise RuntimeError("No held-out episode is long enough for history_len + chunk_len")
        self.valid_episode_indices = [
            i for i, ep in enumerate(episodes)
            if len(ep["states"]) >= history_len + chunk_len
        ]
        if not self.valid_episode_indices:
            raise RuntimeError("No episode is long enough for requested history/chunk length")

    def __len__(self) -> int:
        if self.training:
            return len(self.valid_episode_indices) * self.samples_per_episode
        return len(self.fixed_samples)

    def __getitem__(self, index: int):
        if self.training:
            ei = self.valid_episode_indices[index % len(self.valid_episode_indices)]
            ep = self.episodes[ei]
            max_start = len(ep["states"]) - self.history_len - self.chunk_len + 2
            start = random.randint(0, max_start - 1)
        else:
            ei, start = self.fixed_samples[index]
            ep = self.episodes[ei]

        hist_end = start + self.history_len
        action_start = hist_end - 1  # current observation predicts current + future chunk
        image_ids = ep["frame_ids"][start:hist_end]
        camera_arrays = []
        ep_name = ep["file"].stem + ".mp4"
        missing = [cam for cam in self.cameras if cam not in self.video_paths.get(ep_name, {})]
        if missing:
            raise FileNotFoundError(f"Missing {missing} for {ep_name}; indexed cameras: {list(self.video_paths.get(ep_name, {}))}")
        for cam in self.cameras:
            arr = decode_window(self.video_paths[ep_name][cam], image_ids, self.width, self.height)
            camera_arrays.append(arr)
        # [T,Ncam,3,H,W]
        images = np.stack(camera_arrays, axis=1).transpose(0, 1, 4, 2, 3).copy()
        states = ep["states"][start:hist_end].copy()
        actions = ep["actions"][action_start:action_start + self.chunk_len].copy()
        if len(actions) != self.chunk_len:
            raise RuntimeError(f"Bad chunk length in {ep_name}: {len(actions)}")
        return torch.from_numpy(images), torch.from_numpy(states), torch.from_numpy(actions)


class MultiCameraEncoder(nn.Module):
    """One shared visual stem with explicit camera identity embeddings."""
    def __init__(self, n_cameras: int, dim: int):
        super().__init__()
        self.n_cameras = n_cameras
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
            nn.Linear(96 * 4, dim), nn.LayerNorm(dim), nn.GELU(),
        )
        self.camera_embedding = nn.Parameter(torch.randn(1, 1, n_cameras, dim) * 0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # [B,T,Ncam,3,H,W] -> [B,T,Ncam,D]
        b, t, n, c, h, w = images.shape
        x = images.reshape(b * t * n, c, h, w)
        feat = self.cnn(x).reshape(b, t, n, -1)
        return feat + self.camera_embedding


class ACTChunkPolicy(nn.Module):
    """ACT-style CVAE + transformer chunk decoder; inference uses z=0."""
    def __init__(self, n_cameras: int, state_dim: int, action_dim: int, chunk_len: int, dim: int = 128):
        super().__init__()
        self.visual = MultiCameraEncoder(n_cameras, dim)
        self.state_embed = nn.Sequential(nn.Linear(state_dim, dim), nn.LayerNorm(dim), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.obs_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.action_embed = nn.Linear(action_dim, dim)
        self.action_pos = nn.Parameter(torch.randn(1, chunk_len, dim) * 0.02)
        vae_layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.vae_encoder = nn.TransformerEncoder(vae_layer, num_layers=2)
        self.to_mu = nn.Linear(dim, dim)
        self.to_logvar = nn.Linear(dim, dim)
        self.z_proj = nn.Linear(dim, dim)
        self.chunk_queries = nn.Parameter(torch.randn(1, chunk_len, dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(dim, 4, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.action_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, action_dim))

    def forward(self, images, states, target_actions=None):
        last_views = self.visual(images[:, -1:]).squeeze(1)
        last_state = self.state_embed(states[:, -1]).unsqueeze(1)
        memory = self.obs_encoder(torch.cat([last_views, last_state], dim=1))
        mu = logvar = None
        if target_actions is not None:
            a = self.action_embed(target_actions) + self.action_pos
            cls = self.cls.expand(images.shape[0], -1, -1)
            s = self.state_embed(states[:, -1]).unsqueeze(1)
            latent_tokens = self.vae_encoder(torch.cat([cls, s, a], dim=1))
            mu = self.to_mu(latent_tokens[:, 0])
            logvar = self.to_logvar(latent_tokens[:, 0]).clamp(-5.0, 2.0)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = torch.zeros(images.shape[0], self.chunk_queries.shape[-1], device=images.device, dtype=images.dtype)
        query = self.chunk_queries.expand(images.shape[0], -1, -1) + self.z_proj(z).unsqueeze(1)
        decoded = self.decoder(query, memory)
        return self.action_head(decoded), mu, logvar


class TTTKVBLayer(nn.Module):
    """Compact differentiable K/V fast-weight update over the observation history."""
    def __init__(self, dim: int, hidden: int = 64, inner_lr: float = 0.5):
        super().__init__()
        self.w1_init = nn.Parameter(torch.empty(dim, hidden))
        self.b1_init = nn.Parameter(torch.zeros(hidden))
        self.w2_init = nn.Parameter(torch.empty(hidden, dim))
        self.b2_init = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.w1_init)
        nn.init.xavier_uniform_(self.w2_init)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.log_inner_lr = nn.Parameter(torch.tensor(math.log(inner_lr)))
        self.gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, d = tokens.shape
        # Keep the small inner-loop algebra in fp32 for numerical stability.
        w1 = self.w1_init.unsqueeze(0).expand(b, -1, -1).clone()
        b1 = self.b1_init.unsqueeze(0).expand(b, -1).clone()
        w2 = self.w2_init.unsqueeze(0).expand(b, -1, -1).clone()
        b2 = self.b2_init.unsqueeze(0).expand(b, -1).clone()
        lr = self.log_inner_lr.float().exp().clamp(1e-4, 2.0)
        outputs = []
        for ti in range(t):
            x = tokens[:, ti].float()
            key = F.normalize(self.to_k(x).float(), dim=-1)
            value = F.normalize(self.to_v(x).float(), dim=-1)
            query = F.normalize(self.to_q(x).float(), dim=-1)
            pre = torch.bmm(key.unsqueeze(1), w1).squeeze(1) + b1
            hidden = F.relu(pre)
            pred_value = torch.bmm(hidden.unsqueeze(1), w2).squeeze(1) + b2
            error = pred_value - value
            inv_d = 1.0 / float(d)
            grad_w2 = hidden.unsqueeze(2) * error.unsqueeze(1) * inv_d
            grad_b2 = error * inv_d
            grad_hidden = torch.bmm(error.unsqueeze(1), w2.transpose(1, 2)).squeeze(1) * inv_d
            grad_pre = grad_hidden * (pre > 0).to(grad_hidden.dtype)
            grad_w1 = key.unsqueeze(2) * grad_pre.unsqueeze(1)
            grad_b1 = grad_pre
            w1 = w1 - lr * grad_w1
            b1 = b1 - lr * grad_b1
            w2 = w2 - lr * grad_w2
            b2 = b2 - lr * grad_b2
            q_hidden = F.relu(torch.bmm(query.unsqueeze(1), w1).squeeze(1) + b1)
            retrieved = torch.bmm(q_hidden.unsqueeze(1), w2).squeeze(1) + b2
            outputs.append(x + torch.tanh(self.gate) * retrieved)
        return torch.stack(outputs, dim=1).to(tokens.dtype)


class TTTChunkPolicy(nn.Module):
    """History-conditioned chunk policy with a TTT-KVB-style fast-weight memory."""
    def __init__(self, n_cameras: int, state_dim: int, action_dim: int, chunk_len: int, dim: int = 128):
        super().__init__()
        self.visual = MultiCameraEncoder(n_cameras, dim)
        self.state_embed = nn.Sequential(nn.Linear(state_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.ttt = TTTKVBLayer(dim, hidden=64, inner_lr=0.5)
        dec_layer = nn.TransformerDecoderLayer(dim, 4, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.chunk_queries = nn.Parameter(torch.randn(1, chunk_len, dim) * 0.02)
        self.action_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, action_dim))

    def forward(self, images, states):
        visual = self.visual(images).mean(dim=2)  # camera-aware visual history [B,T,D]
        proprio = self.state_embed(states)
        tokens = self.fuse(torch.cat([visual, proprio], dim=-1))
        memory = self.ttt(tokens)
        queries = self.chunk_queries.expand(images.shape[0], -1, -1)
        decoded = self.decoder(queries, memory)
        return self.action_head(decoded)


def make_model(name: str, ncam: int, state_dim: int, action_dim: int, chunk_len: int) -> nn.Module:
    if name == "act":
        return ACTChunkPolicy(ncam, state_dim, action_dim, chunk_len)
    if name == "ttt":
        return TTTChunkPolicy(ncam, state_dim, action_dim, chunk_len)
    raise ValueError(name)


def get_norm_stats(episodes: list[dict[str, Any]]):
    states = np.concatenate([e["states"] for e in episodes], axis=0)
    actions = np.concatenate([e["actions"] for e in episodes], axis=0)
    return tuple(torch.tensor(x, dtype=torch.float32) for x in (
        states.mean(0), np.maximum(states.std(0), 1e-4),
        actions.mean(0), np.maximum(actions.std(0), 1e-4),
    ))


def make_preview(episode: dict[str, Any], video_paths: dict[str, dict[str, Path]], cameras: list[str], out: Path):
    stem = episode["file"].stem + ".mp4"
    panels = []
    preview_frame_id = int(episode["frame_ids"][len(episode["frame_ids"]) // 2])
    for cam in cameras:
        p = video_paths[stem][cam]
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_FRAMES, preview_frame_id)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot decode preview from {p}")
        h, w = frame.shape[:2]
        panels.append(frame)
        print(f"Camera {cam.rsplit('.', 1)[-1]}: {w}x{h} | {p}")
    # Preserve native resolution; no artificial upscaling.
    preview = np.concatenate(panels, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), preview)
    return out


def evaluate(model, loader, device, s_mean, s_std, a_mean, a_std, model_name: str, amp: bool):
    model.eval()
    abs_sum = None
    sq_sum = 0.0
    count = 0
    norm_abs_sum = 0.0
    with torch.inference_mode():
        for images, states, actions in loader:
            images = images.to(device, non_blocking=True).float().div_(255.0)
            states = states.to(device, non_blocking=True).float()
            actions = actions.to(device, non_blocking=True).float()
            states_n = (states - s_mean) / s_std
            actions_n = (actions - a_mean) / a_std
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(amp and device.type == "cuda")):
                if model_name == "act":
                    pred_n, _, _ = model(images, states_n, target_actions=None)
                else:
                    pred_n = model(images, states_n)
            pred = pred_n.float() * a_std + a_mean
            diff = pred - actions
            if abs_sum is None:
                abs_sum = diff.abs().sum(dim=(0, 1)).double()
            else:
                abs_sum += diff.abs().sum(dim=(0, 1)).double()
            sq_sum += float((diff.double() ** 2).sum().item())
            norm_abs_sum += float((pred_n.float() - actions_n).abs().sum().item())
            count += actions.shape[0] * actions.shape[1]
    model.train()
    per_dim = (abs_sum / max(count, 1)).cpu().numpy().tolist()
    return {
        "val_raw_mae": float(np.sum(per_dim) / len(per_dim)),
        "val_raw_rmse": float(math.sqrt(sq_sum / max(count * len(per_dim), 1))),
        "val_norm_mae": float(norm_abs_sum / max(count * len(per_dim), 1)),
        "per_dim_mae": per_dim,
    }


def atomic_save(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_csv(rows: list[dict], path: Path):
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows: list[dict], per_dim: list[float], out_dir: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        steps = [r["step"] for r in rows]
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
        axes[0].plot(steps, [r["train_action_l1"] for r in rows], label="Train action L1")
        axes[0].set_title(f"{title}: training action loss")
        axes[0].set_xlabel("Optimizer step")
        axes[0].set_ylabel("Normalized L1")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].plot(steps, [r["val_norm_mae"] for r in rows], label="Held-out normalized MAE")
        axes[1].set_title("Held-out action prediction error (lower is better)")
        axes[1].set_xlabel("Optimizer step")
        axes[1].set_ylabel("Normalized MAE")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.savefig(out_dir / "training_curves.png", dpi=160)
        plt.close(fig)
    if per_dim:
        fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
        ax.bar(np.arange(len(per_dim)), per_dim)
        ax.set_title(f"{title}: held-out MAE by action dimension")
        ax.set_xlabel("Action dimension (left arm 0–6, right arm 7–13)")
        ax.set_ylabel("MAE in original action units")
        ax.set_xticks(np.arange(len(per_dim)))
        ax.grid(True, axis="y", alpha=0.3)
        fig.savefig(out_dir / "per_joint_mae.png", dpi=160)
        plt.close(fig)


def train_one(
    model_name: str,
    train_eps: list[dict[str, Any]],
    val_eps: list[dict[str, Any]],
    video_paths: dict[str, dict[str, Path]],
    cameras: list[str],
    args,
    device: torch.device,
    preview_path: Path,
):
    seed_all(args.seed)
    out = args.out_dir / model_name
    out.mkdir(parents=True, exist_ok=True)
    s_mean, s_std, a_mean, a_std = get_norm_stats(train_eps)
    s_mean_d, s_std_d = s_mean.to(device), s_std.to(device)
    a_mean_d, a_std_d = a_mean.to(device), a_std.to(device)

    train_ds = YAMChunkDataset(
        train_eps, video_paths, cameras, args.history_len, args.chunk_len,
        args.image_width, args.image_height, training=True,
        samples_per_episode=args.samples_per_episode,
    )
    val_ds = YAMChunkDataset(
        val_eps, video_paths, cameras, args.history_len, args.chunk_len,
        args.image_width, args.image_height, training=False,
        windows_per_episode=args.val_windows_per_episode,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0),
        drop_last=True, generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)

    state_dim = int(train_eps[0]["states"].shape[-1])
    action_dim = int(train_eps[0]["actions"].shape[-1])
    if state_dim != 14 or action_dim != 14:
        raise ValueError(f"Expected 14D YAM state/action, got {state_dim}/{action_dim}")

    model = make_model(model_name, len(cameras), state_dim, action_dim, args.chunk_len).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    run = None
    if args.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("W&B requested but missing. Install with: uv pip install wandb") from exc
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            group="yam-fruit-basket-act-vs-ttt",
            name=f"{model_name}-seed{args.seed}-hist{args.history_len}-chunk{args.chunk_len}",
            job_type="train",
            config={
                "model": model_name, "seed": args.seed, "steps": args.steps,
                "batch_size": args.batch_size, "history_len": args.history_len,
                "chunk_len": args.chunk_len, "image_width": args.image_width,
                "image_height": args.image_height, "learning_rate": args.lr,
                "kl_weight": args.kl_weight, "train_episodes": len(train_eps),
                "validation_episodes": len(val_eps), "camera_keys": cameras,
                "parameter_count": params, "dataset": "fruit_basket",
            },
            tags=["YAM", "MuJoCo-data", "ACT-baseline" if model_name == "act" else "TTT-KVB"],
        )
        run.log({"camera/native_preview": wandb.Image(str(preview_path))}, step=0)

    print(f"\n[{model_name.upper()}] parameters: {params:,} | train windows dataset: {len(train_ds)} | val windows: {len(val_ds)}")
    print(f"[{model_name.upper()}] resolution: {args.image_width}x{args.image_height}; context: {args.history_len}; action chunk: {args.chunk_len}")

    history: list[dict] = []
    best_mae = float("inf")
    best_per_dim: list[float] = []
    data_iter = iter(train_loader)
    running_action = 0.0
    running_total = 0.0
    running_kl = 0.0
    running_n = 0
    start_time = time.time()

    for step in range(1, args.steps + 1):
        try:
            images, states, actions = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            images, states, actions = next(data_iter)
        images = images.to(device, non_blocking=True).float().div_(255.0)
        states = states.to(device, non_blocking=True).float()
        actions = actions.to(device, non_blocking=True).float()
        states_n = (states - s_mean_d) / s_std_d
        actions_n = (actions - a_mean_d) / a_std_d

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(args.amp and device.type == "cuda")):
            if model_name == "act":
                pred_n, mu, logvar = model(images, states_n, target_actions=actions_n)
                action_l1 = F.l1_loss(pred_n, actions_n)
                kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1))
                loss = action_l1 + args.kl_weight * kl
            else:
                pred_n = model(images, states_n)
                action_l1 = F.l1_loss(pred_n, actions_n)
                kl = torch.zeros((), device=device)
                loss = action_l1
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_action += float(action_l1.detach())
        running_total += float(loss.detach())
        running_kl += float(kl.detach())
        running_n += 1

        if step % args.log_every == 0 or step == 1:
            train_action = running_action / max(running_n, 1)
            train_total = running_total / max(running_n, 1)
            train_kl = running_kl / max(running_n, 1)
            elapsed = time.time() - start_time
            lr = optimizer.param_groups[0]["lr"]
            print(f"[{model_name}] step {step:5d}/{args.steps} | train L1 {train_action:.4f} | total {train_total:.4f} | {elapsed/60:.1f} min", flush=True)
            if run is not None:
                run.log({
                    "train/action_l1": train_action, "train/total_loss": train_total,
                    "train/kl": train_kl, "train/lr": lr,
                    "system/gpu_memory_mb": torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0,
                }, step=step)
            running_action = running_total = running_kl = 0.0
            running_n = 0

        should_eval = (step % args.eval_every == 0) or (step == args.steps)
        if should_eval:
            metrics = evaluate(model, val_loader, device, s_mean_d, s_std_d, a_mean_d, a_std_d, model_name, args.amp)
            train_l1_for_row = train_action if (step % args.log_every == 0 or step == 1) else float(action_l1.detach())
            row = {
                "step": step,
                "train_action_l1": float(train_l1_for_row),
                "val_norm_mae": metrics["val_norm_mae"],
                "val_raw_mae": metrics["val_raw_mae"],
                "val_raw_rmse": metrics["val_raw_rmse"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(row)
            print(f"[{model_name}] validation | norm MAE {metrics['val_norm_mae']:.5f} | raw MAE {metrics['val_raw_mae']:.5f} | raw RMSE {metrics['val_raw_rmse']:.5f}", flush=True)
            if run is not None:
                log_data = {
                    "val/normalized_mae": metrics["val_norm_mae"],
                    "val/action_mae_original_units": metrics["val_raw_mae"],
                    "val/action_rmse_original_units": metrics["val_raw_rmse"],
                }
                for i, value in enumerate(metrics["per_dim_mae"]):
                    log_data[f"val/action_dim_{i:02d}_mae"] = value
                run.log(log_data, step=step)

            ckpt = {
                "model_name": model_name, "model": model.state_dict(),
                "state_mean": s_mean.cpu(), "state_std": s_std.cpu(),
                "action_mean": a_mean.cpu(), "action_std": a_std.cpu(),
                "camera_keys": cameras, "state_dim": state_dim, "action_dim": action_dim,
                "image_width": args.image_width, "image_height": args.image_height,
                "history_len": args.history_len, "chunk_len": args.chunk_len,
                "step": step, "val_metrics": metrics,
                "config": vars(args) | {"data_dir": str(getattr(args, "data_dir", "")), "out_dir": str(args.out_dir)},
            }
            atomic_save(ckpt, out / "last.pt")
            if step % args.save_every == 0 or step == args.steps:
                shutil.copy2(out / "last.pt", out / f"step_{step:06d}.pt")
            if metrics["val_raw_mae"] < best_mae:
                best_mae = metrics["val_raw_mae"]
                best_per_dim = metrics["per_dim_mae"]
                shutil.copy2(out / "last.pt", out / "best.pt")
            save_csv(history, out / "metrics.csv")
            make_plots(history, best_per_dim if best_per_dim else metrics["per_dim_mae"], out, model_name.upper())
            if run is not None and args.wandb_checkpoint_every > 0 and step % args.wandb_checkpoint_every == 0:
                checkpoint_artifact = __import__("wandb").Artifact(
                    f"yam-{model_name}-step-{step:06d}", type="model",
                    metadata={"step": step, "validation_action_mae": metrics["val_raw_mae"]},
                )
                checkpoint_artifact.add_file(str(out / "last.pt"))
                run.log_artifact(checkpoint_artifact)

    summary = {
        "model": model_name, "best_validation_action_mae": best_mae,
        "best_per_dimension_mae": best_per_dim, "best_checkpoint": str(out / "best.pt"),
        "last_checkpoint": str(out / "last.pt"), "parameters": params,
        "steps": args.steps, "train_episodes": len(train_eps), "validation_episodes": len(val_eps),
        "history_len": args.history_len, "chunk_len": args.chunk_len,
        "resolution": [args.image_width, args.image_height],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if run is not None:
        wandb = __import__("wandb")
        run.log({
            "plots/training_curves": wandb.Image(str(out / "training_curves.png")),
            "plots/per_joint_mae": wandb.Image(str(out / "per_joint_mae.png")),
        }, step=args.steps)
        run.summary.update(summary)
        artifact = wandb.Artifact(f"yam-{model_name}-checkpoints", type="model", metadata=summary)
        for name in ["best.pt", "last.pt", "metrics.csv", "summary.json", "training_curves.png", "per_joint_mae.png"]:
            path = out / name
            if path.exists():
                artifact.add_file(str(path))
        artifact.add_file(str(preview_path), name="camera_preview_native.png")
        run.log_artifact(artifact)
        run.finish()
    print(f"[{model_name}] best held-out MAE: {best_mae:.6f} | outputs: {out}")
    return summary, history, best_per_dim


def make_comparison_plot(results: dict[str, tuple[dict, list[dict], list[float]]], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name, (_, rows, _) in results.items():
        if rows:
            axes[0].plot([r["step"] for r in rows], [r["val_raw_mae"] for r in rows], marker="o", label=name.upper())
    axes[0].set_title("Held-out action MAE vs training steps")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("MAE in original action units")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    names = list(results)
    vals = [results[n][0]["best_validation_action_mae"] for n in names]
    axes[1].bar([n.upper() for n in names], vals)
    axes[1].set_title("Best held-out action MAE")
    axes[1].set_ylabel("MAE in original action units (lower is better)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.savefig(out / "act_vs_ttt_comparison.png", dpi=170)
    plt.close(fig)
    if all(results[n][2] for n in names):
        fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
        x = np.arange(len(results[names[0]][2]))
        width = 0.38
        if "act" in results:
            ax.bar(x - width / 2, results["act"][2], width, label="ACT")
        if "ttt" in results:
            ax.bar(x + width / 2, results["ttt"][2], width, label="TTT")
        ax.set_title("Held-out action MAE by YAM joint / gripper dimension")
        ax.set_xlabel("Action dimension (left arm 0–6, right arm 7–13)")
        ax.set_ylabel("MAE in original action units")
        ax.set_xticks(x)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.savefig(out / "per_joint_comparison.png", dpi=170)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lerobot/yam_tabletop_v1/fruit_basket"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/act_vs_ttt_fruit_basket"))
    p.add_argument("--models", choices=["act", "ttt", "both"], default="both")
    p.add_argument("--preview-only", action="store_true", help="Validate dataset/video paths and save native-resolution camera preview, then exit")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--history-len", type=int, default=8)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--image-width", type=int, default=320)
    p.add_argument("--image-height", type=int, default=240)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--samples-per-episode", type=int, default=32)
    p.add_argument("--val-windows-per-episode", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--kl-weight", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="yam-fruit-basket-act-vs-ttt")
    p.add_argument("--wandb-entity", type=str, default="")
    p.add_argument("--wandb-checkpoint-every", type=int, default=1000)
    args = p.parse_args()
    args.amp = not args.no_amp
    args.data_dir = args.data_dir.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()

    seed_all(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    info_path = args.data_dir / "meta/info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found: {info_path}")
    info = json.loads(info_path.read_text())
    cameras = ordered_cameras(info["features"])
    parquet_files = sorted((args.data_dir / "data").rglob("episode_*.parquet"), key=ep_num)
    if not parquet_files:
        raise FileNotFoundError(f"No episode Parquet files under {args.data_dir / 'data'}")
    video_paths = find_video_index(args.data_dir, cameras)

    print(f"Dataset: {args.data_dir}")
    print(f"Robot: {info.get('robot_type')} | FPS: {info.get('fps')} | episodes: {len(parquet_files)}")
    print(f"Cameras: {cameras}")
    for cam in cameras:
        count = sum(cam in by_cam for by_cam in video_paths.values())
        print(f"Video index {cam}: {count} episodes")
    if len(parquet_files) != 100:
        print(f"NOTE: expected 100 episodes from the selected subset, found {len(parquet_files)}")

    # Load all state/action arrays and validate camera mapping before any GPU work.
    episodes = [read_parquet_episode(f) for f in parquet_files]
    missing = []
    for ep in episodes:
        name = ep["file"].stem + ".mp4"
        absent = [c for c in cameras if c not in video_paths.get(name, {})]
        if absent:
            missing.append((name, absent, list(video_paths.get(name, {}))))
    if missing:
        details = "\n".join(f"{n}: missing {m}; found {f}" for n, m, f in missing[:8])
        raise FileNotFoundError(f"Incomplete camera videos for {len(missing)} episodes:\n{details}\nCheck dataset/ and data/ paths; no symlinks are required.")

    split_path = args.out_dir / "episode_split.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_names = [e["file"].name for e in episodes]
    if split_path.exists():
        split = json.loads(split_path.read_text())
        if split.get("all_episodes") != all_names:
            raise RuntimeError(f"Existing split {split_path} belongs to a different episode set. Remove it only if you intentionally want a new split.")
        train_names, val_names = set(split["train"]), set(split["validation"])
        train_eps = [e for e in episodes if e["file"].name in train_names]
        val_eps = [e for e in episodes if e["file"].name in val_names]
    else:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(episodes))
        n_val = max(1, int(round(0.1 * len(episodes))))
        val_set = set(order[:n_val].tolist())
        train_eps = [e for i, e in enumerate(episodes) if i not in val_set]
        val_eps = [e for i, e in enumerate(episodes) if i in val_set]
        split = {
            "all_episodes": all_names,
            "train": [e["file"].name for e in train_eps],
            "validation": [e["file"].name for e in val_eps],
            "seed": args.seed,
        }
        split_path.write_text(json.dumps(split, indent=2))
    print(f"Episode split: {len(train_eps)} train / {len(val_eps)} held-out; saved at {split_path}")

    preview_path = make_preview(train_eps[0], video_paths, cameras, args.out_dir / "camera_preview_native.png")
    print(f"Native camera preview saved: {preview_path}")
    if args.preview_only:
        print("Preview-only validation passed. No model was trained.")
        return
    models = ["act", "ttt"] if args.models == "both" else [args.models]
    results = {}
    for name in models:
        summary, rows, per_dim = train_one(
            name, train_eps, val_eps, video_paths, cameras, args, device, preview_path,
        )
        results[name] = (summary, rows, per_dim)
    if len(results) == 2:
        make_comparison_plot(results, args.out_dir)
        report = {
            name: results[name][0] for name in results
        }
        (args.out_dir / "comparison.json").write_text(json.dumps(report, indent=2))
        a = report["act"]["best_validation_action_mae"]
        t = report["ttt"]["best_validation_action_mae"]
        relative = (a - t) / max(a, 1e-12) * 100.0
        print("\n=== ACT vs TTT summary ===")
        print(f"ACT best held-out action MAE: {a:.6f}")
        print(f"TTT best held-out action MAE: {t:.6f}")
        print(f"TTT relative MAE reduction vs ACT: {relative:+.2f}% (positive means TTT lower error)")
        print("Important: this is offline action imitation error, not MuJoCo task success.")
        print(f"Comparison plot: {args.out_dir / 'act_vs_ttt_comparison.png'}")
        if args.wandb:
            import wandb
            comparison_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                group="yam-fruit-basket-act-vs-ttt",
                name="act-vs-ttt-summary",
                job_type="comparison",
            )
            comparison_run.log({
                "comparison/act_best_heldout_mae": a,
                "comparison/ttt_best_heldout_mae": t,
                "comparison/ttt_mae_reduction_percent": relative,
                "comparison/plot": wandb.Image(str(args.out_dir / "act_vs_ttt_comparison.png")),
            })
            comparison_artifact = wandb.Artifact("yam-act-vs-ttt-comparison", type="evaluation")
            comparison_artifact.add_file(str(args.out_dir / "comparison.json"))
            comparison_artifact.add_file(str(args.out_dir / "act_vs_ttt_comparison.png"))
            if (args.out_dir / "per_joint_comparison.png").exists():
                comparison_artifact.add_file(str(args.out_dir / "per_joint_comparison.png"))
            comparison_run.log_artifact(comparison_artifact)
            comparison_run.finish()
    print(f"\nAll outputs: {args.out_dir}")


if __name__ == "__main__":
    main()
