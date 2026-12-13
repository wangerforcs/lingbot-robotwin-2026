#!/usr/bin/env python3
"""
RoboTwin 干净对照数据集：克隆 v21 —— 不删帧(不去停顿)，只剔除离群 episode（保留完整帧/视频原样）
=====================================================================
背景：
  post-train 用 "去停顿+nopause norm" 导致 lift_pot/hanging_mug 崩盘。
  为隔离 "去停顿" 变量，本脚本克隆原始 v21：
     - 完整保留所有帧（不做停顿删除）
     - 只剔除 25 个关节角超 ±π 的离群 episode（整集删掉，不删其中的帧）
     - 视频/图像文件原样拷贝（复用，不改帧偏移）
     - 重算 data/meta/episodes 索引与 stats.json、norm_stats.json

优点：不需重新编码视频（视频字节原样复制），数分钟完成。输出结构与 LeRobot 兼容。
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

JOINT = [d for d in range(14) if d not in (6, 13)]  # 非夹爪关节，用于判定离群


def detect_outlier_eps(actions_by_ep):
    """{ep: action(NA))}. 返回离群 episode 集合"""
    out = set()
    for ep, A in actions_by_ep.items():
        if A.shape[1] == 14:
            if np.any(np.abs(A[:, JOINT]) > np.pi):
                out.add(ep)
        else:
            if np.any(np.abs(A) > np.pi):
                out.add(ep)
    return out


def clone(src, dst):
    src, dst = Path(src), Path(dst)
    assert src.is_dir(), f"src missing {src}"
    assert not (dst / "meta/info.json").exists(), f"dst already exists: {dst}"
    dst.mkdir(parents=True, exist_ok=True)

    # ---------- 原始数据帧 ----------
    data_files = sorted((src / "data").rglob("*.parquet"))
    df_parts = []
    for f in data_files:
        df_parts.append(pd.read_parquet(f))
    df = pd.concat(df_parts, ignore_index=True)
    df = df.sort_values("index").reset_index(drop=True)
    print(f"原帧: {len(df)}  原episodes: {df.episode_index.nunique()}")

    # ---------- 判定离群集 ----------
    acts = df.groupby("episode_index")["action"].apply(lambda x: np.stack(x.values)).to_dict()
    out_eps = detect_outlier_eps(acts)
    print(f"去离群 episodes: {sorted(out_eps)} ({len(out_eps)} 集)")

    keep = ~df.episode_index.isin(out_eps)
    df_keep = df[keep].copy().reset_index(drop=True)

    # 重排全局 index 与 episode_index 连续（LeRobot 要求 episode_index 0..n-1 无空洞）
    old2new = {int(e): new for new, e in enumerate(sorted(df_keep.episode_index.unique()))}
    df_keep["episode_index"] = df_keep["episode_index"].map(old2new)
    df_keep["index"] = np.arange(len(df_keep))   # 全局索引连续
    # (frame_index 每集内连续 0..n-1，未删帧，保持不变)
    print(f"保留帧: {len(df_keep)}  保留集: {len(old2new)}")

    # ---------- 拷贝视频/图片目录（原样，含离群集孤儿 chunk，无害） ----------
    for sub in ("videos", "images"):
        if (src / sub).exists():
            print(f"副本 copy {sub} ...")
            shutil.copytree(src / sub, dst / sub)

    # ---------- 写 data parquet（保留单文件结构） ----------
    data_out = dst / "data"
    data_out.mkdir(parents=True, exist_ok=True)
    (data_out / "chunk-000").mkdir(exist_ok=True)
    df_keep.to_parquet(data_out / "chunk-000" / "file-000.parquet", index=False)
    print(f"写 data parquet: {len(df_keep)} 行")

    # ---------- 重建 meta/episodes ----------
    info = json.load(open(src / "meta" / "info.json"))
    info["total_episodes"] = int(df_keep.episode_index.nunique())
    info["total_frames"] = int(len(df_keep))

    eps = pd.read_parquet(src / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    eps = eps[~eps.episode_index.isin(out_eps)].copy().reset_index(drop=True)
    eps["episode_index"] = eps["episode_index"].map(old2new)
    eps = eps.sort_values("episode_index").reset_index(drop=True)

    # 重算 dataset_from/to_index（按保留帧全局 index 连续性）
    idx_df = df_keep.groupby("episode_index")["index"]
    fmin = idx_df.min(); fmax = idx_df.max()
    for i, row in eps.iterrows():
        e = int(row.episode_index)
        assert e in fmin, f"episode {e} 不在保留集"
        eps.at[i, "dataset_from_index"] = int(fmin[e])
        eps.at[i, "dataset_to_index"] = int(fmax[e]) + 1
    # video from/to timestamp 与 chunk/file_index 保持不变（每集帧完整保留，视频未改）

    meta_dir = dst / "meta"
    (meta_dir / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    eps.to_parquet(meta_dir / "episodes" / "chunk-000" / "file-000.parquet", index=False)
    print(f"meta/episodes 重写: {len(eps)} 集")

    # ---------- tasks.parquet 拷贝 ----------
    shutil.copy2(src / "meta" / "tasks.parquet", meta_dir / "tasks.parquet")
    json.dump(info, open(meta_dir / "info.json", "w"), indent=2)

    # ---------- stats.json 重算 ----------
    def feat_stats(col):
        arr = np.stack(col.values)
        return {"min": arr.min(0).tolist(), "max": arr.max(0).tolist(),
                "mean": arr.mean(0).tolist(), "std": arr.std(0).tolist(), "count": [len(arr)]}
    stats = {
        "episode_index": {"min": [int(df_keep.episode_index.min())], "max": [int(df_keep.episode_index.max())],
                          "mean": [float(df_keep.episode_index.mean())], "std": [float(df_keep.episode_index.std())],
                          "count": [len(df_keep)]},
        "task_index": {"min": [int(df_keep.task_index.min())], "max": [int(df_keep.task_index.max())],
                       "mean": [float(df_keep.task_index.mean())], "std": [float(df_keep.task_index.std())],
                       "count": [len(df_keep)]},
        "index": {"min": [0], "max": [len(df_keep) - 1], "mean": [(len(df_keep) - 1) / 2],
                  "std": [float(np.std(np.arange(len(df_keep))))], "count": [len(df_keep)]},
        "action": feat_stats(df_keep["action"]),
        "observation.state": feat_stats(df_keep["observation.state"]),
    }
    # 视频/图像 stats 保持原始(内容未变)
    for cam in ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"):
        if cam in json.load(open(src / "meta" / "stats.json")):
            stats[cam] = json.load(open(src / "meta" / "stats.json"))[cam]
    json.dump(stats, open(meta_dir / "stats.json", "w"), indent=2)
    print("  stats.json 重算完成")

    # ---------- norm_stats.json（只去离群，不去停） ----------
    ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    EFF = [6, 13]

    def compute_norm(arrs):
        A = np.concatenate(arrs, axis=0)
        return {"mean": A.mean(0).tolist(), "std": A.std(0).tolist(),
                "q01": np.percentile(A, 1, axis=0).tolist(),
                "q02": np.percentile(A, 2, axis=0).tolist(),
                "q98": np.percentile(A, 98, axis=0).tolist(),
                "q99": np.percentile(A, 99, axis=0).tolist()}

    A_all = np.stack(df_keep["action"].values)
    S_all = np.stack(df_keep["observation.state"].values)
    norm = {
        "action.arm.position": compute_norm([A_all[:, ARM]]),
        "action.effector.position": compute_norm([A_all[:, EFF]]),
        "observation.state.arm.position": compute_norm([S_all[:, ARM]]),
        "observation.state.effector.position": compute_norm([S_all[:, EFF]]),
    }
    norm_out = {
        "norm_stats": norm,
        "count": int(len(df_keep)),
        "meta.note": "克隆自 v21：不删帧(不去停)，只去离群(剔除离群ep)。norm 基于保留帧计算。",
    }
    json.dump(norm_out, open(dst / "norm_stats.json", "w"), indent=2)
    print(f"  norm_stats.json 完成 (count={len(df_keep)})")

    print(f"\n完成 → {dst}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/RoboTwin_lerobot_v21")
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    clone(a.src, a.dst)