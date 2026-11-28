# 已完成实验记录

所有分数均为开发验证集，不是冻结测试集成绩。

| 日期 | 实验 | 更新 | 验证结果 | 主要观察 | 记录位置 |
| --- | --- | ---: | ---: | --- | --- |
| 2026-11-28 | W0 原权重 | 0 | 0/20 | 格式/参数错误占主导 | `agent_order/artifacts/w0_validation20_sft_v1_20261128/` |
| 2026-11-28 | 早期 pilot，LR 5e-6 | 20 | 0/20 | invalid_arguments 17 | `agent_order/artifacts/sft_pilot_3090_lr5e6_20261128/` |
| 2026-11-28 | 输入标记对齐 pilot，LR 3e-6 | 200 | 44/100 | 调用格式稳定；仍有目标/状态错误 | `agent_order/artifacts/sft_pilot_aligned_200_20261128/` |
| 2026-11-28 | 输入标记对齐全量训练集，LR 3e-6 | 1,000 | 57/100 | 详情查询17/17；属性取消8/17 | `agent_order/artifacts/sft_epoch1_server_20261128/` |
| 2026-11-28 | 日志功能冒烟检查 | 1 | 非评测 | JSONL 开始/逐步/完成事件均实时写入；不作为模型结果 | `agent_order/artifacts/sft_logging_smoke_20261128/` |

1000步实验配置：RTX 3090 GPU 0，batch 1，1536 tokens，FP16 autocast + GradScaler，
训练集1000条完整一轮，loss 1.829降至0.011，峰值PyTorch已分配约1.59 GiB；
权重严格重载通过，SHA256 `6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88`。

100条验证任务中57条成功。失败首错：最终结果不一致18、错误目标订单13、状态不一致11、
未知订单1；另有1条达到工具调用上限。Badcase详情：
`agent_order/artifacts/sft_epoch1_server_validation100_20261128/badcase_analysis.json`。

旧实验没有自动逐步落盘 stdout；本文件只记录可从summary/report核验的内容。后续新实验
使用 `agent_order.sft_pilot` 会将每步日志实时追加至 `experiment_logs/runs.jsonl` 和
各实验目录的 `steps.jsonl`。
