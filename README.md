# LingBot-VLA 2.0 · RoboTwin 竞赛项目

本仓库收录 6B 模型的后训练、数据处理和 RoboTwin 评测代码。比赛提交使用第二阶段的 `global_step_8000`。可先查看[复现与调优说明](lingbot2026/04_复现与调优说明/reproduction_report.md)和[分任务评测结果](lingbot2026/01_评测结果/results.json)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `lingbot-vla-v2/` | 训练、推理、部署代码，含本地修改、归一化统计和实验记录 |
| `RoboTwin/` | 评测源码、任务配置、XPolicyLab 和 cuRobo 源码 |
| `scripts/` | 数据清洗、分阶段训练和批量评测脚本 |
| `lingbot2026/` | 提交时的代码快照、评测结果和复现报告 |
| `eval_output/`、`logs/` | 历次评测输出和运行日志 |
| [问题记录](ISSUES_NOTE.md)、[问答](QA.md) | 环境配置和调试经验 |

## 准备与运行

1. 按 [LingBot-VLA](lingbot-vla-v2/README.md) 和 [RoboTwin](RoboTwin/README.md) 的说明准备 `lingbotvla` 与 `RoboTwin` 两个 Conda 环境。若 Conda 安装在其他目录，请设置 `CONDA_SH` 指向其 `etc/profile.d/conda.sh`。
2. 按 RoboTwin 说明在其目录运行 `bash script/_download_assets.sh` 获取仿真素材。若使用内置 cuRobo，需另行恢复其 `src/curobo/content/assets/`。
3. 准备 LingBot-VLA 2.0、Qwen3-VL 和 MoGe 权重及 LeRobot 数据。以下示例中的路径需替换为本机绝对路径。

```bash
export MODEL_ROOT=/path/to/lingbot-vla-v2-6b
export QWEN3VL=/path/to/Qwen3-VL-4B-Instruct
export MOGE_PT=/path/to/moge/model.pt
export DATA_DIR=/path/to/RoboTwin_lerobot_v21
bash run_train.sh

TASK_CONFIG=demo_clean bash run_eval.sh /path/to/hf_ckpt "$QWEN3VL"
```

训练入口会重新生成根目录的 `robotwin_train_config.yaml`。历史脚本、提交快照和日志保留了原机器路径，复用时需检查。仓库不含模型权重、运行环境、训练数据和仿真素材。第三方代码保留各自的许可说明。
