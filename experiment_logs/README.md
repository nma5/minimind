# 实验日志

训练脚本会同时生成两种日志：JSONL 用于机器审计，纯文本 `.log` 用于直接阅读。
每个实验的开始、每一步 loss/梯度/耗时和最终资源/检查点结果都会实时写入，日志每次写入都会 flush。

在本地 PowerShell 查看服务器实时总日志：

```powershell
ssh xjtuljm3 "tail -f /mnt/data0/lh/projects/minimind/experiment_logs/runs.jsonl"
```

推荐直接查看可读文本总日志：

```powershell
ssh xjtuljm3 "tail -f /mnt/data0/lh/projects/minimind/experiment_logs/runs.log"
```

查看单次实验：

```powershell
ssh xjtuljm3 "tail -f /mnt/data0/lh/projects/minimind/agent_order/artifacts/<实验目录>/steps.jsonl"
```

查看单次训练的可读日志：

```powershell
ssh xjtuljm3 "tail -f /mnt/data0/lh/projects/minimind/agent_order/artifacts/<实验目录>/train.log"
```

查看已写入的最近日志：

```powershell
ssh xjtuljm3 "tail -n 30 /mnt/data0/lh/projects/minimind/experiment_logs/runs.jsonl"
```

评测脚本会逐任务 flush 原始轨迹；评测运行时可查看：

```powershell
ssh xjtuljm3 "tail -f /mnt/data0/lh/projects/minimind/agent_order/artifacts/<评测目录>/traces.jsonl"
```

历史结果摘要见 `history.md`；此前运行没有逐步持久化 stdout，不能补造逐步 loss。
