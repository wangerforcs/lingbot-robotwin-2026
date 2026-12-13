#!/usr/bin/env python3
"""
Remove "pause"/stall ("停顿") frames from a RoboTwin LeRobot v3 dataset and write a
cleaned copy with re-encoded videos.

Rule (keep first & last of each stall plateau, drop the middle):
    A frame i is "stalled edge" if ||action[i]-action[i-1]|| < vel_thr.
    A maximal run of consecutive stalled edges `s..e-1` forms a static plateau of
    frames `s..e`. If plateau length >= min_run, the plateau's first and last
    frames are kept and all middle frames are removed.

Usage:
    python process_pause_remove.py --src data/RoboTwin_lerobot_v21 \
        --dst data/RoboTwin_lerobot_v21_nopause \
        [--vel-thr 1e-3] [--min-run 3] [--threads 4] [--start 0] [--end 2500]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES


def build_writer_features(reader):
    feat = {}
    for k, ft in reader.meta.features.items():
        if k in DEFAULT_FEATURES:
            continue
        feat[k] = {"dtype": ft["dtype"], "shape": ft["shape"], "names": ft["names"]}
        if ft.get("info"):
            feat[k]["info"] = ft["info"]
    return feat


def pause_removal_mask(action: np.ndarray, vel_thr: float, min_run: int):
    """Return boolean keep-mask (True = keep frame), the keep-past-and-last rule.

    Also returns list of (start, end_excl, removed) for reporting.
    """
    n = action.shape[0]
    keep = np.ones(n, dtype=bool)
    runs = []
    if n >= 2:
        slow = np.linalg.norm(np.diff(action, axis=0), axis=1) < vel_thr
        i = 0
        while i < len(slow):
            if slow[i]:
                j = i
                while j < len(slow) and slow[j]:
                    j += 1
                plateau_frames = (j - i) + 1  # frames i..j
                if plateau_frames >= min_run:
                    middle = slice(i + 1, j)  # remove frames i+1 .. j-1
                    keep[middle] = False
                    runs.append((i, j + 1, plateau_frames - 2))
                i = j
            else:
                i += 1
    return keep, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--vel-thr", type=float, default=1e-3)
    ap.add_argument("--min-run", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4, help="image writer threads for SVT encode")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2500)
    ap.add_argument("--log", default=None, help="path to per-episode stats CSV")
    a = ap.parse_args()

    src = Path(a.src)
    dst = Path(a.dst)
    assert src.is_dir(), f"src not found: {src}"
    assert not (dst.is_file()), f"dst exists as a file: {dst}"

    stats_path = Path(a.log) if a.log else dst / "pause_remove_stats.csv"

    reader = LeRobotDataset(str(src))
    total_episodes = reader.meta.total_episodes
    a.end = a.end if a.end <= total_episodes else total_episodes
    assert a.start < a.end <= total_episodes, f"range {a.start}:{a.end} invalid (total {total_episodes})"

    info = reader.meta.info
    fps = info["fps"]
    robot_type = info["robot_type"]

    # --- create writer (dst must NOT already be an existing lerobot dataset) ---
    dst.parent.mkdir(parents=True, exist_ok=True)
    if (dst / "meta/info.json").exists():
        raise SystemExit(
            f"dst {dst} already contains a dataset. Pass a fresh --dst (or delete it first). "
            "Pause-removal writer appends are not supported; rerun the full range."
        )
    feat = build_writer_features(reader)
    writer = LeRobotDataset.create(
        dst.name,
        fps=fps,
        features=feat,
        root=str(dst),
        robot_type=robot_type,
        use_videos=True,
        tolerance_s=0.0001,
        image_writer_processes=0,
        image_writer_threads=a.threads,
        video_backend="av1",
    )
    print(f"writer created at {dst}")

# per-episode stats
    stats_file = dst / "pause_remove_stats.csv"

    t_total = time.time()
    for ep in range(a.start, a.end):
        meta = reader.meta.episodes[ep]
        g0 = meta["dataset_from_index"]
        g1 = meta["dataset_to_index"]
        task = meta["tasks"][0]

        # collect the action array for this episode
        acts = []
        for g in range(g0, g1):
            acts.append(reader[g]["action"].numpy())
        action = np.stack(acts)

        keep, runs = pause_removal_mask(action, a.vel_thr, a.min_run)
        removed = g1 - g0 - int(keep.sum())

        t0 = time.time()
        keep_idx = np.flatnonzero(keep)
        for idx in keep_idx:
            item = reader[g0 + int(idx)]
            frame = {
                "task": task,
                "observation.state": item["observation.state"],
                "action": item["action"],
            }
            for cam in reader.meta.camera_keys:
                frame[cam] = item[cam]
            writer.add_frame(frame)
        writer.save_episode()

        # append one stats line (robust resume)
        line = f"{ep},{g1-g0},{int(keep.sum())},{removed},{len(runs)},{time.time()-t0:.2f}"
        if not stats_file.exists():
            stats_file.write_text("episode_index,frame_in,frame_out,removed,runs,time_s\n")
        with open(stats_file, "a") as fh:
            fh.write(line + "\n")

        if (ep - a.start + 1) % 20 == 0 or ep == a.end - 1:
            elapsed = time.time() - t_total
            done = ep - a.start + 1
            rate = done / elapsed if elapsed > 0 else 0
            eta = (a.end - a.start - done) / rate / 3600 if rate > 0 else 0
            print(
                f"[{done}/{(a.end-a.start)}] ep={ep} removed={removed} in {elapsed:.0f}s "
                f"({rate:.2f} ep/s, ETA {eta:.2f}h)",
                flush=True,
            )

    print(f"\nDone. wrote episodes to {dst}")
    print(f"stats: {stats_file}")
    print(f"\nDone. wrote {a.end - a.start} episodes to {dst}")
    print(f"stats: {dst / 'pause_remove_stats.csv'}")


if __name__ == "__main__":
    main()