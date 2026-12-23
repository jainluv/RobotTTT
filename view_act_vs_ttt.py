#!/usr/bin/env python3
"""Offline replay: compare saved ACT and TTT policies against held-out YAM demos.

This is dataset replay, not a closed-loop MuJoCo rollout.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

import train_act_vs_ttt as experiment


def load_policy(path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = experiment.make_model(
        ckpt["model_name"], len(ckpt["camera_keys"]), ckpt["state_dim"],
        ckpt["action_dim"], ckpt["chunk_len"],
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    stats = {
        k: ckpt[k].to(device).float()
        for k in ("state_mean", "state_std", "action_mean", "action_std")
    }
    return model, ckpt, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lerobot/yam_tabletop_v1/fruit_basket"))
    p.add_argument("--act", type=Path, default=Path("outputs/act_vs_ttt_fruit_basket/act/best.pt"))
    p.add_argument("--ttt", type=Path, default=Path("outputs/act_vs_ttt_fruit_basket/ttt/best.pt"))
    p.add_argument("--episode", type=int, default=18)
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/act_vs_ttt_fruit_basket/replays"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act, act_ckpt, act_stats = load_policy(args.act.expanduser().resolve(), device)
    ttt, ttt_ckpt, ttt_stats = load_policy(args.ttt.expanduser().resolve(), device)
    cameras = act_ckpt["camera_keys"]
    if cameras != ttt_ckpt["camera_keys"]:
        raise RuntimeError("ACT and TTT checkpoints use different camera order")
    if act_ckpt["image_width"] != ttt_ckpt["image_width"] or act_ckpt["image_height"] != ttt_ckpt["image_height"]:
        raise RuntimeError("ACT and TTT checkpoints use different image resolutions")
    if act_ckpt["history_len"] != ttt_ckpt["history_len"] or act_ckpt["chunk_len"] != ttt_ckpt["chunk_len"]:
        raise RuntimeError("ACT and TTT checkpoints use different history/chunk lengths")
    hist_len = int(act_ckpt["history_len"])
    width, height = int(act_ckpt["image_width"]), int(act_ckpt["image_height"])

    root = args.data_dir.expanduser().resolve()
    files = sorted((root / "data").rglob("episode_*.parquet"), key=experiment.ep_num)
    ep_file = next((f for f in files if experiment.ep_num(f) == args.episode), None)
    if ep_file is None:
        raise FileNotFoundError(f"Episode {args.episode} not found under {root / 'data'}")
    episode = experiment.read_parquet_episode(ep_file)
    video_index = experiment.find_video_index(root, cameras)
    video_map = video_index.get(ep_file.stem + ".mp4", {})
    missing = [c for c in cameras if c not in video_map]
    if missing:
        raise FileNotFoundError(f"Missing videos for episode: {missing}")

    caps = {}
    for cam in cameras:
        cap = cv2.VideoCapture(str(video_map[cam]))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_map[cam]}")
        caps[cam] = cap

    image_hist = deque(maxlen=hist_len)
    state_hist = deque(maxlen=hist_len)
    act_errors, ttt_errors = [], []
    rows = []
    actions = episode["actions"]
    states = episode["states"]
    frame_ids = episode["frame_ids"]
    total = len(states) if args.max_frames <= 0 else min(len(states), args.max_frames)
    delay = max(1, int(1000.0 / max(args.fps, 1.0)))
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_w, panel_h = 640, 480
    canvas = np.zeros((panel_h + 155, panel_w * len(cameras), 3), dtype=np.uint8)
    cv2.namedWindow("ACT vs TTT | YAM demo replay", cv2.WINDOW_NORMAL)
    print(f"Episode {args.episode:06d} | frames {total} | context {hist_len} | chunk {act_ckpt['chunk_len']}")
    print("The screen shows predictions against recorded actions, not closed-loop simulation.")
    print("Controls: SPACE pause/resume | Q/ESC quit")
    paused = False

    previous_fid = None
    try:
        for i in range(total):
            native_panels = []
            model_views = []
            fid = int(frame_ids[i])
            for cam in cameras:
                cap = caps[cam]
                # Seek if this episode's frame indices are not contiguous.
                if previous_fid is None or fid != previous_fid + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {fid} from {video_map[cam]}")
                native_panels.append(bgr)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                small = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                model_views.append(small.transpose(2, 0, 1))
            image_hist.append(np.stack(model_views, axis=0))  # [Ncam,3,H,W]
            state_hist.append(states[i].copy())
            while len(image_hist) < hist_len:
                image_hist.appendleft(image_hist[0].copy())
                state_hist.appendleft(state_hist[0].copy())

            imgs = torch.from_numpy(np.stack(list(image_hist))).unsqueeze(0).to(device).float().div_(255.0)
            sts = torch.from_numpy(np.stack(list(state_hist))).unsqueeze(0).to(device).float()

            preds = {}
            with torch.inference_mode():
                for name, model, stats, ckpt in (
                    ("ACT", act, act_stats, act_ckpt),
                    ("TTT", ttt, ttt_stats, ttt_ckpt),
                ):
                    stn = (sts - stats["state_mean"]) / stats["state_std"].clamp_min(1e-4)
                    # ACT consumes only the latest observation internally; TTT reads all history frames.
                    if name == "ACT":
                        chunk = model(imgs, stn, target_actions=None)[0][0]
                    else:
                        chunk = model(imgs, stn)[0]
                    preds[name] = (chunk.float() * stats["action_std"] + stats["action_mean"]).cpu().numpy()

            previous_fid = fid
            target = actions[i]
            ae = float(np.sqrt(np.mean((preds["ACT"][0] - target) ** 2)))
            te = float(np.sqrt(np.mean((preds["TTT"][0] - target) ** 2)))
            act_errors.append(ae)
            ttt_errors.append(te)
            rows.append({"frame": i, "frame_index": fid, "act_rmse": ae, "ttt_rmse": te})

            for j, panel in enumerate(native_panels):
                x0 = j * panel_w
                canvas[:panel_h, x0:x0 + panel_w] = panel
                cv2.putText(canvas, cameras[j].rsplit(".", 1)[-1].upper(), (x0 + 16, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            y = panel_h + 32
            cv2.putText(canvas, f"Episode {args.episode:06d} | frame {i + 1}/{total} | native camera view 640x480",
                        (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            y += 34
            cv2.putText(canvas, f"ACT current RMSE {ae:.4f} | running {np.mean(act_errors):.4f}    TTT current RMSE {te:.4f} | running {np.mean(ttt_errors):.4f}",
                        (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 1)
            y += 32
            cv2.putText(canvas, "Lower replay error = closer to the demo; it does not equal basket-placement success.",
                        (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1)
            cv2.imshow("ACT vs TTT | YAM demo replay", canvas)
            key = cv2.waitKey(0 if paused else delay) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = not paused
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()

    csv_path = out_dir / f"episode_{args.episode:06d}_errors.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if act_errors:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
        ax.plot([r["frame"] for r in rows], act_errors, label="ACT")
        ax.plot([r["frame"] for r in rows], ttt_errors, label="TTT")
        ax.set_title(f"Episode {args.episode}: one-step replay RMSE")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Action RMSE (original units)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plot_path = out_dir / f"episode_{args.episode:06d}_action_error.png"
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
        print(f"ACT mean replay RMSE: {np.mean(act_errors):.6f}")
        print(f"TTT mean replay RMSE: {np.mean(ttt_errors):.6f}")
        print(f"Saved: {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
