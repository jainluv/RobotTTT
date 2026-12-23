#!/usr/bin/env python3
"""Offline replay viewer for a trained robotttt_train.py checkpoint.

Shows the three recorded cameras and compares the policy's predicted 14D action
against the recorded action on a selected episode. This is not a simulator rollout.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from train import RoboTTTPolicy


def episode_number(path: Path) -> int:
    m = re.search(r"episode_(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def find_episode_videos(project_root: Path, data_root: Path, episode_stem: str, camera_keys: list[str]):
    paths = []
    seen = set()
    for search_root in (data_root, project_root):
        if not search_root.exists():
            continue
        for p in search_root.rglob(f"{episode_stem}.mp4"):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            paths.append(p)

    result = {}
    for key in camera_keys:
        matches = [p for p in paths if key in p.as_posix()]
        if not matches:
            suffix = key.rsplit(".", 1)[-1]
            matches = [p for p in paths if p.parent.name.endswith(suffix)]
        if not matches:
            raise FileNotFoundError(
                f"Missing {key} video for {episode_stem}. Searched under {data_root} and {project_root}."
            )
        result[key] = matches[0]
    return result


def load_video_frames(path: Path, frame_ids: np.ndarray, width: int, height: int) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    wanted = sorted(set(int(x) for x in frame_ids))
    if not wanted:
        cap.release()
        return {}

    frames: dict[int, np.ndarray] = {}
    current = 0
    target_index = 0
    ok, frame = cap.read()
    while ok and target_index < len(wanted):
        target = wanted[target_index]
        if current == target:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames[target] = frame
            target_index += 1
        current += 1
        if target_index < len(wanted):
            ok, frame = cap.read()
    cap.release()

    missing = [x for x in wanted if x not in frames]
    if missing:
        raise RuntimeError(f"{path} has no decoded frames for frame indices {missing[:8]}")
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/robotttt_smoke/last.pt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/lerobot/yam_tabletop_v1/fruit_basket"))
    ap.add_argument("--episode", type=int, default=18, help="Episode number, e.g. 18")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    args = ap.parse_args()

    project_root = Path.cwd().resolve()
    data_root = args.data_dir.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. The 25-step smoke test must finish and save last.pt first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    camera_keys = ckpt["camera_keys"]
    image_width = int(ckpt["image_width"])
    image_height = int(ckpt["image_height"])
    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])
    token_dim = int(ckpt.get("token_dim", 128))

    info_path = data_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    episode_files = sorted((data_root / "data").rglob("episode_*.parquet"), key=episode_number)
    episode_file = next((p for p in episode_files if episode_number(p) == args.episode), None)
    if episode_file is None:
        raise FileNotFoundError(f"Could not find episode_{args.episode:06d}.parquet under {data_root / 'data'}")

    table = pq.read_table(episode_file)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if "frame_index" in table.column_names:
        frame_ids = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
        order = np.argsort(frame_ids)
        frame_ids, states, actions = frame_ids[order], states[order], actions[order]
    else:
        frame_ids = np.arange(len(states), dtype=np.int64)

    video_paths = find_episode_videos(project_root, data_root, episode_file.stem, camera_keys)
    print("Episode:", episode_file.name)
    for key, path in video_paths.items():
        print(f"{key}: {path}")

    videos = {
        key: load_video_frames(path, frame_ids, image_width, image_height)
        for key, path in video_paths.items()
    }
    ordered_keys = camera_keys

    model = RoboTTTPolicy(3 * len(camera_keys), state_dim, action_dim, token_dim=token_dim)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    s_mean = ckpt["state_mean"].to(device).float()
    s_std = ckpt["state_std"].to(device).float().clamp_min(1e-4)
    a_mean = ckpt["action_mean"].to(device).float()
    a_std = ckpt["action_std"].to(device).float().clamp_min(1e-4)

    seq_len = int(ckpt.get("config", {}).get("seq_len", 16))
    seq_len = max(1, seq_len)
    total = len(states) if args.max_frames <= 0 else min(len(states), args.max_frames)
    wait_ms = max(1, int(1000.0 / max(args.fps, 1.0)))
    errors = []
    paused = False
    i = 0

    print(f"Loaded checkpoint step={ckpt.get('step')} val_mse={ckpt.get('val_mse')}")
    print("Controls: SPACE pause/resume | LEFT/RIGHT step | Q/ESC quit")

    cv2.namedWindow("RoboTTT smoke-test replay", cv2.WINDOW_NORMAL)
    while i < total:
        start = max(0, i - seq_len + 1)
        image_seq = []
        state_seq = []
        for j in range(start, i + 1):
            camera_parts = [videos[key][int(frame_ids[j])] for key in ordered_keys]
            image_seq.append(np.concatenate(camera_parts, axis=-1).transpose(2, 0, 1))
            state_seq.append(states[j])
        while len(image_seq) < seq_len:
            image_seq.insert(0, image_seq[0])
            state_seq.insert(0, state_seq[0])

        image_tensor = torch.from_numpy(np.stack(image_seq)).unsqueeze(0).to(device).float() / 255.0
        state_tensor = torch.from_numpy(np.stack(state_seq)).unsqueeze(0).to(device).float()
        state_norm = (state_tensor - s_mean) / s_std
        with torch.inference_mode():
            pred_norm = model(image_tensor, state_norm)[0, -1]
            pred_action = (pred_norm * a_std + a_mean).cpu().numpy()

        target_action = actions[i]
        frame_error = float(np.sqrt(np.mean((pred_action - target_action) ** 2)))
        errors.append(frame_error)
        mean_error = float(np.mean(errors))

        panel_w, panel_h = 480, 360
        canvas = np.zeros((panel_h + 175, panel_w * 3, 3), dtype=np.uint8)
        for col, key in enumerate(ordered_keys[:3]):
            frame = videos[key][int(frame_ids[i])]
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame_bgr = cv2.resize(frame_bgr, (panel_w, panel_h))
            x0 = col * panel_w
            canvas[:panel_h, x0:x0 + panel_w] = frame_bgr
            label = key.rsplit(".", 1)[-1].upper()
            cv2.putText(canvas, label, (x0 + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        y = panel_h + 28
        cv2.putText(canvas, f"Episode {args.episode:06d}  frame {i + 1}/{total}  checkpoint step {ckpt.get('step')}",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1)
        y += 28
        cv2.putText(canvas, f"Current action RMSE: {frame_error:.4f}    running RMSE: {mean_error:.4f}",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 180), 1)
        y += 27
        left_p, left_t = np.round(pred_action[:7], 2), np.round(target_action[:7], 2)
        right_p, right_t = np.round(pred_action[7:14], 2), np.round(target_action[7:14], 2)
        cv2.putText(canvas, "ARM 1 pred: " + np.array2string(left_p, precision=2, separator=","),
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        y += 24
        cv2.putText(canvas, "ARM 1 demo: " + np.array2string(left_t, precision=2, separator=","),
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)
        y += 24
        cv2.putText(canvas, "ARM 2 pred: " + np.array2string(right_p, precision=2, separator=","),
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        y += 24
        cv2.putText(canvas, "ARM 2 demo: " + np.array2string(right_t, precision=2, separator=","),
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)

        cv2.imshow("RoboTTT smoke-test replay", canvas)
        keycode = cv2.waitKey(0 if paused else wait_ms) & 0xFF
        if keycode in (27, ord("q")):
            break
        if keycode == ord(" "):
            paused = not paused
        elif keycode == 81:  # left arrow on some OpenCV builds
            i = max(0, i - 1)
        elif keycode == 83:  # right arrow on some OpenCV builds
            i = min(total - 1, i + 1)
        elif not paused:
            i += 1

    cv2.destroyAllWindows()
    if errors:
        print(f"Viewed {len(errors)} frames. Mean action RMSE: {np.mean(errors):.6f}")


if __name__ == "__main__":
    main()
