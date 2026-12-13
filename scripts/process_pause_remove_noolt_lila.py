#!/usr/bin/env python3
"""
RoboTwin LeRobot 数据清洗（融合 LiLa-WAM 的做法与参数）
=====================================================
两个处理：

1) 去停顿（作者 clean_dataset_stationary.py 逻辑，默认参数一致）
   - 判定：帧间 max|diff|(所有 14 维 action) < threshold(=1e-6) 的连续段为静止
   - 删除：对静止区间 [n, m)，实际删除 [n+margin, m-margin)，margin=1（保留边界过渡）
   - min_duration=1

2) 归一化统计（去离群，仿 LiLa-WAM calc_stat_remove_outlier.py）
   - 计算 norm_stats 时，排除"任一关节角(除夹爪 dim6,13)绝对值超过 π"的 episode
   - 对保留 episode 计算 mean/std/q01/q02/q99/q98（兼容 LingBot bounds_99_woclip）
   - 输出到 --norm-out（默认 dst/norm_stats.json）

数据格式：LeRobot v3（parquet action/state + 3 路 MP4 视频），通过 lerobot 重建。
生成的新数据集由 lerobot writer 重写（含重编码视频与对齐帧）。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES


# ---------- LiLa-WAM 默认参数 ----------
THR = 1e-6
MIN_DUR = 1
MARGIN = 1


def build_writer_features(reader):
    feat = {}
    for k, ft in reader.meta.features.items():
        if k in DEFAULT_FEATURES:
            continue
        feat[k] = {"dtype": ft["dtype"], "shape": ft["shape"], "names": ft["names"]}
        if ft.get("info"):
            feat[k]["info"] = ft["info"]
    return feat


# ---------- 去停顿 ----------
def detect_stationary_segments(actions, threshold=THR, min_duration=MIN_DUR):
    """检测静止区间。返回 [(start,end)半开)。"""
    T = actions.shape[0]
    if T < 2:
        return []
    diffs = np.abs(np.diff(actions, axis=0))
    still = np.max(diffs, axis=1) < threshold
    segs = []
    i = 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]:
                j += 1
            if (j - i + 1) >= min_duration:
                segs.append((i, j + 1))
            i = j
        else:
            i += 1
    return segs


def compute_keep_mask(T, segments, margin=MARGIN):
    """返回 keep mask: 静止段 [n+m, m-m) 删除。"""
    keep = np.ones(T, dtype=bool)
    for s, e in segments:
        su, eu = s + margin, e - margin
        if su >= eu:
            continue
        su, eu = max(0, su), min(T, eu)
        keep[su:eu] = False
    return keep


# =================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--norm-out", default=None, help="归一化统计输出 json（默认 dst/norm_stats.json）")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2500)
    ap.add_argument("--vel-thr", type=float, default=THR)
    ap.add_argument("--margin", type=int, default=MARGIN)
    ap.add_argument("--min-dur", type=int, default=MIN_DUR)
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst).resolve()
    assert src.is_dir(), f"src not found: {src}"
    assert not (dst / "meta/info.json").exists(), f"dst 已存在数据集: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)

    reader = LeRobotDataset(str((src).resolve()), root=str(src.resolve()))
    total = reader.meta.total_episodes
    a.end = min(a.end, total)
    assert a.start < a.end <= total, f"range {a.start}:{a.end} invalid (total {total})"

    info = reader.meta.info
    feat = build_writer_features(reader)
    writer = LeRobotDataset.create(
        dst.name, fps=info["fps"], features=feat, root=str(dst),
        robot_type=info["robot_type"], use_videos=True, tolerance_s=0.0001,
        image_writer_processes=0, image_writer_threads=a.threads, video_backend="av1",
    )
    print(f"writer created: {dst}")

    stats_file = dst / "pause_remove_stats.csv"
    if not stats_file.exists():
        stats_file.write_text("episode_index,frame_in,frame_out,removed,runs,time_s\n")

    # 索引约定：action/state 14 维 = 左右各 7（6 臂 + 1 夹爪）；arm=除夹爪 12 维，eff=夹爪 2 维
    ARM_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]   # 12 维手臂
    EFF_IDX = [6, 13]                                    # 2 维夹爪
    GRIPPER_DIMS = {6, 13}
    accum = {k: [] for k in ("action.arm", "action.eff", "state.arm", "state.eff")}
    n_outlier = 0

    t_total = time.time()
    for ep in range(a.start, a.end):
        meta = reader.meta.episodes[ep]
        g0, g1 = meta["dataset_from_index"], meta["dataset_to_index"]
        task = meta["tasks"][0]

        # 收集该集 action + state
        acts, states = [], []
        for g in range(g0, g1):
            it = reader[g]
            acts.append(it["action"].numpy())
            states.append(it["observation.state"].numpy())
        action = np.stack(acts)
        state = np.stack(states)

        # 去停顿
        segs = detect_stationary_segments(action, threshold=a.vel_thr, min_duration=a.min_dur)
        keep = compute_keep_mask(len(action), segs, margin=a.margin)
        removed = len(action) - int(keep.sum())

        # 写入
        t0 = time.time()
        keep_idx = np.flatnonzero(keep)
        for idx in keep_idx:
            it = reader[g0 + int(idx)]
            frame = {
                "task": task,
                "observation.state": it["observation.state"],
                "action": it["action"],
            }
            for cam in reader.meta.camera_keys:
                frame[cam] = it[cam]
            writer.add_frame(frame)
        writer.save_episode()

        with open(stats_file, "a") as fh:
            fh.write(f"{ep},{g1-g0},{int(keep.sum())},{removed},{len(segs)},{time.time()-t0:.2f}\n")

        # 归一化收集（用保留帧）
        k_action = action[keep]
        k_state = state[keep]
        # 离群判断：任一关节角(除夹爪)超 ±π（仅计数，不剔除，所有集都进 norm）
        outlier = bool(np.any(np.abs(k_action[:, [d for d in range(14) if d not in GRIPPER_DIMS]]) > np.pi))
        if outlier:
            n_outlier += 1
        accum["action.arm"].append(k_action[:, ARM_IDX])
        accum["action.eff"].append(k_action[:, EFF_IDX])
        accum["state.arm"].append(k_state[:, ARM_IDX])
        accum["state.eff"].append(k_state[:, EFF_IDX])

        if (ep - a.start + 1) % 25 == 0 or ep == a.end - 1:
            el = time.time() - t_total
            done = ep - a.start + 1
            rate = done / el
            eta = (a.end - a.start - done) / rate / 3600 if rate else 0
            print(f"[{done}/{(a.end-a.start)}] ep={ep} removed={removed} outlier={n_outlier} {rate:.2f}ep/s ETA {eta:.2f}h", flush=True)

    # ===== 归一化统计 =====
    print("computing norms...")
    out_key_map = {
        "action.arm": "action.arm.position",
        "action.eff": "action.effector.position",
        "state.arm": "observation.state.arm.position",
        "state.eff": "observation.state.effector.position",
    }
    norm = {}
    total_count = 0
    for key, arrs in accum.items():
        if not arrs:
            continue
        A = np.concatenate(arrs, axis=0)  # (N, D)
        q01 = np.percentile(A, 1, axis=0)
        q02 = np.percentile(A, 2, axis=0)
        q98 = np.percentile(A, 98, axis=0)
        q99 = np.percentile(A, 99, axis=0)
        norm[out_key_map[key]] = {
            "mean": A.mean(0).tolist(),
            "std": A.std(0).tolist(),
            "q01": q01.tolist(),
            "q02": q02.tolist(),
            "q98": q98.tolist(),
            "q99": q99.tolist(),
        }
        total_count += A.shape[0]
    norm_out = Path(a.norm_out) if a.norm_out else dst / "norm_stats.json"
    norm_out.write_text(
        json.dumps({"norm_stats": norm, "count": int(total_count),
                    "meta": {"outlier_episodes_included": n_outlier}}, indent=2)
    )
    print(f"norm stats -> {norm_out}  (all episodes incl {n_outlier} outlier episodes)")


if __name__ == "__main__":
    main()