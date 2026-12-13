#!/usr/bin/env python3
"""
RoboTwin LeRobot 数据清洗（只去离群，不去停顿）
====================================================
背景：
  前一轮 "去停顿 + 去离群" 导致 lift_pot / hanging_mug 崩盘（96% -> 14%）。
  根因：LingBot 依赖均匀帧率（ure_future_image/video、effective_fps、get_delta_timestamps），
        去停顿产生非均匀帧间距被当作均匀学习，且删掉"驻留保持"帧。

本脚本：**不做任何停顿删除**，完整保留原始帧；只做两件事：
  1) 逐 episode 剔除"离群"集（任一非夹爪关节角绝对值 > pi，仿 LiLa-WAM calc_stat_remove_outlier.py）
     从数据集中删除，且不进入 norm 统计（防污染 min/max/quantile）。
  2) 用保留集重算 norm_stats（mean/std/q01/q02/q98/q99，兼容 LingBot bounds_99_woclip）。

生成的新数据集由 LelRobot writer 重写（重编码视频 + 对齐帧），帧数 = 原始 v21 完整帧数（去掉离群集）。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES

# 索引约定：action/state 14 维 = 左右各 7（6 臂 + 1 夹爪）；arm=除夹爪 12 维，eff=夹爪 2 维
ARM_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]   # 12 维手臂
EFF_IDX = [6, 13]                                    # 2 维夹爪
GRIPPER_DIMS = {6, 13}
JOINT_DIMS = [d for d in range(14) if d not in GRIPPER_DIMS]  # 用于离群判断的关节维


def build_writer_features(reader):
    feat = {}
    for k, ft in reader.meta.features.items():
        if k in DEFAULT_FEATURES:
            continue
        feat[k] = {"dtype": ft["dtype"], "shape": ft["shape"], "names": ft["names"]}
        if ft.get("info"):
            feat[k]["info"] = ft["info"]
    return feat


def episode_is_outlier(action):
    """任一非夹爪关节角绝对值 > pi 即视为离群集。"""
    if action.ndim == 2 and action.shape[1] == 14:
        return bool(np.any(np.abs(action[:, JOINT_DIMS]) > np.pi))
    return bool(np.any(np.abs(action) > np.pi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--norm-out", default=None, help="归一化统计输出 json（默认 dst/norm_stats.json）")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2500)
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

    stats_file = dst / "outlier_only_stats.csv"
    if not stats_file.exists():
        stats_file.write_text("episode_index,frames,outlier\n")

    accum = {k: [] for k in ("action.arm", "action.eff", "state.arm", "state.eff")}
    n_outlier = 0
    written_episodes = []

    t_total = time.time()
    for ep in range(a.start, a.end):
        meta = reader.meta.episodes[ep]
        g0, g1 = meta["dataset_from_index"], meta["dataset_to_index"]
        task = meta["tasks"][0]

        # 收集该集 action + state（所有帧，不做停顿删除）
        acts, states = [], []
        for g in range(g0, g1):
            it = reader[g]
            acts.append(it["action"].numpy())
            states.append(it["observation.state"].numpy())
        action = np.stack(acts)
        state = np.stack(states)

        is_outlier = episode_is_outlier(action)

        with open(stats_file, "a") as fh:
            fh.write(f"{ep},{g1-g0},{int(is_outlier)}\n")

        if is_outlier:
            n_outlier += 1
            continue  # 整集剔除：不入训练数据，不入归一化统计

        # 完整写入该集全部帧
        for g in range(g0, g1):
            it = reader[g]
            frame = {
                "task": task,
                "observation.state": it["observation.state"],
                "action": it["action"],
            }
            for cam in reader.meta.camera_keys:
                frame[cam] = it[cam]
            writer.add_frame(frame)
        writer.save_episode()

        # 归一化收集（同集，非离群）
        accum["action.arm"].append(action[:, ARM_IDX])
        accum["action.eff"].append(action[:, EFF_IDX])
        accum["state.arm"].append(state[:, ARM_IDX])
        accum["state.eff"].append(state[:, EFF_IDX])

        if (ep - a.start + 1) % 25 == 0 or ep == a.end - 1:
            el = time.time() - t_total
            done = ep - a.start + 1
            rate = done / el if el else 0
            eta = (a.end - a.start - done) / rate / 3600 if rate else 0
            print(f"[{done}/{a.end-a.start}] ep={ep} outlier={n_outlier} {rate:.2f}ep/s ETA {eta:.2f}h", flush=True)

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
        json.dumps({
            "norm_stats": norm,
            "count": int(total_count),
            "meta": {
                "outlier_episodes_skipped": n_outlier,
                "pause_removed": False,
                "note": "只去离群，不去停顿，完整保留原始帧",
            },
        }, indent=2)
    )
    print(f"norm stats -> {norm_out}  (outlier eps skipped: {n_outlier}/{a.end-a.start})")

    with open(stats_file, "a") as fh:
        fh.write(f"\nsummary,episodes_processed={a.end-a.start},outlier_skipped={n_outlier}\n")


if __name__ == "__main__":
    main()