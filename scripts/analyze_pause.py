#!/usr/bin/env python3
"""
Analyze pause ("停顿") structure in a RoboTwin LeRobot dataset and report how
many frames each (vel_thr, min_run) combo would REMOVE, under the rule:

    every contiguous run of >= min_run consecutive stalled frames keeps only
    its first and last frame; all middle frames are dropped.

"Stalled" = frame-to-frame action velocity (L2 over 14-dim action) < vel_thr.

Read-only: prints a report for picking thresholds. Generation is a separate tool.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_actions_by_episode(root: str):
    root = Path(root)
    data_dir = root / "data"
    dfs = []
    for chunk in sorted(data_dir.glob("chunk-*")):
        for parquet in sorted(chunk.glob("*.parquet")):
            dfs.append(pd.read_parquet(parquet, columns=["episode_index", "action"]))
    df = pd.concat(dfs, ignore_index=True)
    eps = {}
    for ep, grp in df.groupby("episode_index", sort=True):
        eps[int(ep)] = np.stack(grp["action"].to_numpy())
    return dict(sorted(eps.items()))


def count_removed_for_runs(action: np.ndarray, vel_thr: float, min_run: int):
    """Return (kept, removed, num_runs) under keep-first+last frame rule.

    An edge is slow if ||a[i] - a[i-1]|| < vel_thr. A maximal run of consecutive
    slow edges from edge `s` .. `e-1` corresponds to a static plateau of frames
    `s..e` (count = e-s+1). For a plateau of >= min_run frames we keep its first
    and last frame and drop the middle.
    """
    n = action.shape[0]
    removed = 0
    num_runs = 0
    if n < 2:
        return n, 0, 0
    vel = np.linalg.norm(np.diff(action, axis=0), axis=1)  # n-1 edges
    slow = vel < vel_thr
    nedges = len(slow)
    i = 0
    while i < nedges:
        if slow[i]:
            j = i
            while j < nedges and slow[j]:
                j += 1
            plateau_frames = (j - i) + 1  # edges i..j-1 -> frames i..j
            if plateau_frames >= min_run:
                removed += plateau_frames - 2
                num_runs += 1
            i = j
        else:
            i += 1
    return n - removed, removed, num_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--vel-thr", type=float, nargs="+", default=[1e-3, 5e-3, 1e-2])
    ap.add_argument("--min-run", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    eps = load_actions_by_episode(a.root)
    if a.limit:
        eps = {k: v for i, (k, v) in enumerate(eps.items()) if i < a.limit}

    print(f"episodes: {len(eps)} over {sum(len(v) for v in eps.values())} frames")
    combos = [(v, m) for v in a.vel_thr for m in a.min_run]
    print("per-episode DELETED frames (of original len) / number of pause runs,\n" + " " * 9 +
          "  " + "  ".join(f"v{v:g}/r{m}" for v, m in combos))

    totals = {c: [0, 0, 0] for c in combos}
    for ep, acts in eps.items():
        cells = []
        for c in combos:
            kept, removed, nrun = count_removed_for_runs(acts, *c)
            totals[c][0] += removed
            totals[c][1] += kept
            totals[c][2] += nrun
            cells.append(f"{removed:>4}/{nrun:<2}")
        print(f"{ep:>6}({acts.shape[0]:>4})  " + "  ".join(cells))

    print("\n===== aggregate (removed frames / %) =====")
    tot_frames = sum(len(v) for v in eps.values())
    for v, m in combos:
        removed, kept, nrun = totals[(v, m)]
        pct = 100.0 * removed / tot_frames
        print(f"vel<{v:<6g} minrun>={m}: removed={removed:>7} ({pct:>5.2f}%)  kept={kept:>7}  runs={nrun}")


if __name__ == "__main__":
    main()