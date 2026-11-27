# Order Agent：第一阶段环境与验证器

这是 MiniMind 订单 Agent 的可执行环境及真实模型评测入口；不会启动训练。
参考策略读取任务生成元数据，用于验证环境与数据，不能当作模型基线。

在 **minimind 仓库根目录**、已激活的 minimind conda 环境中运行：

```powershell
python -m unittest agent_order.test_order -v
python -m agent_order.replay --count 30 --seed 42
```

默认输出到 `agent_order/artifacts/dev_replay/`：

- `tasks.jsonl`：任务、初始数据库、隐藏目标及随机种子，仅供环境/评测侧使用。
- `traces.jsonl`：参考调用、实际工具返回、前后状态、结构化最终结果、成功条件。
- `summary.json`：参考回放统计，不是模型准确率。

## 模块与调用关系

`tasks.generate_tasks()` → `replay.replay()` → `environment.OrderEnvironment.execute()`
→ `verifier.verify()`。

- `environment.py`：4个工具、严格参数检查、当前用户隔离、状态变更、查询超时、reset和日志。
- `tasks.py`：6类任务、同商品不同日期的干扰候选、随机ID与列表顺序、oracle参考操作。
- `verifier.py`：独立计算目标状态与结果，允许不同正确操作路径。
- `replay.py`：有调用预算的开发回放与JSONL输出。
- `test_order.py`：工具边界、状态隔离、确定性、正反验证器回归测试。

## 环境规则

当前用户固定为U1，U2订单不可查看/操作；不存在与无权限都返回order_not_found。
list_orders只返回当前用户的订单ID、商品、日期；详情返回状态。
paid可取消；shipped不可取消；cancelled返回already_cancelled且不重复写入。
schema和可用工具检查由执行器落实，不依赖模型遵守提示词。
查询超时可按工具注入固定次数，明确没有状态副作用；不支持写操作不确定超时。
每次回放使用独立环境，snapshot与输出为副本。

## 任务与回复协议

任务：明确ID查详情、按属性查物流、按属性取消、已发货拒绝、已取消幂等、查询超时恢复。
属性由商品+下单日期唯一确定；列表与ID随机化，当前只生成开发样例，尚无正式训练/测试划分。

第一版最终结果使用结构化对象：

```json
{"order_id":"O1234","outcome":"cancelled","data":{}}
```

outcome支持detail、shipping、cancelled、not_cancellable、already_cancelled。
查询时data必须包含相应详情/物流字段；这只是明确的开发协议，不是开放自然语言评分器。
真实模型适配后需在提示词中说明协议，并自行生成结果；隐藏目标、数据库和oracle回复不能泄漏。

成功：预期数据库状态（包括其他对象不变）、最终结果正确、在调用预算内正常结束。
正确拒绝和幂等处理也是成功。成功标准不强制一条参考调用顺序，也不强制查询；
对查询结果的正确猜测属于输出正确，工具使用质量应另外衡量，不与任务成功混淆。

## 真实模型开发基线

用户提供的纯Dense SFT权重放在 `agent_order/artifacts/weights/full_sft_768.pth`。
加载采用strict=True，并检查词表与共享Embedding/head的一致性；不接受resume检查点。
输出目录必须为空，防止覆盖此前结果。

```powershell
python -m unittest agent_order.test_order agent_order.test_evaluate -v
python -m agent_order.evaluate --weight agent_order/artifacts/weights/full_sft_768.pth --output-dir agent_order/artifacts/my_baseline_v1 --count 30 --seed 42 --device cuda
python -m agent_order.analyze_badcases --run-dir agent_order/artifacts/my_baseline_v1
```

2026-11-26已完成用户提供权重的真实开发基线，目录
`artifacts/baseline_full_sft_20261126/`：30条任务、0条严格成功、20次实际工具调用。
失败分布：额外文本与调用混合10、最终非JSON13、参数错误5、截断2；
不能将严格协议下的0%解读为完全没有工具能力。报告保留实际错误轮输出。
权重63,912,192参数；SHA256与运行配置见run.json。
独立验证适配器与本地原生generate的前12个greedy token一致。
目前46项测试通过；此为开发任务集，不是最终测试成绩，未启动训练。

`run.json`保存模型/模板/tokenizer指纹和预算；`traces.jsonl`保存真实输出、调用与状态；
`summary.json`统计成功及终止原因；分析命令生成`badcase_analysis.json`和`report.md`。
额外文本包围合法调用也会被严格协议拒绝；此分数包含协议遵循能力，不能解读为单独的工具推理能力。
未输出EOS时按截断终止，即使输出看起来可解析也不执行；模型生成按token间检查时间预算，
单次CUDA前向不能被中途抢占。全批调用先校验再执行；工具业务错误会作为观察返回。
这是本地同步工具环境，不支持对远程阻塞工具的硬超时。
显存统计为PyTorch峰值已分配量，不是驱动/桌面/缓存等全部显存占用；耗时含首次运行，非标准吞吐基准。

模型仅接收`Task.public_messages()`、公开工具和协议，不能读取隐藏目标或oracle计划；
测试中的脚本策略只是评测器回归检查，不能当作模型分数。

## 下一阶段

真实模型文本调用解析、轮数/总token/时间预算、首错分类和greedy批量评测已接入；
SFT数据已导出并完成20步资源小试；正式SFT和RL训练尚未开始。
训练与评测应复用本环境，并分别保存实验版本；默认开发产物不进入Git。

## SFT数据 v1（2026-11-27）

```powershell
python -m unittest agent_order.test_order agent_order.test_evaluate agent_order.test_build_sft
python -m agent_order.build_sft --output-dir agent_order/artifacts/my_sft_v1 --train-count 1000 --validation-count 100 --test-count 200 --seed 100000 --max-length 2048
```

输出目录必须为空。已生成版本在`artifacts/sft_v1_20261127/`：训练1000、验证100、测试200。
各集合有`*_sft.jsonl`、`*_tasks.jsonl`和`*_references.jsonl`，另有`manifest.json`和质量报告。
隐藏元数据仅在tasks/references侧；SFT只有对话消息，遵循本地字符串工具字段格式。
每条参考轨迹真实执行并验证状态，使用本地SFTDataset验证assistant-only监督和长度。
最长完整序列1339token，不应使用768/1024默认截断；训练前以1536或2048测显存。

多轮监督对齐可单独审计：

```powershell
python -m agent_order.audit_sft_alignment --data agent_order/artifacts/sft_v1_20261127/train_sft.jsonl --count 1000 --max-length 1536
```

该检查确认助手工具调用和最终结果均进入监督标签，并核对非列表工具调用中的
`order_id`确实存在于标签中；它不替代验证集上的真实模型交互评测。

按intent+商品+日期的属性组划分，不共享精确请求/去ID完整状态/seed，排除已分析开发集。
集合内允许同请求不同状态场景；共享工具和模板，不能当作未见模板或真实业务泛化证据。
测试集仅最终评估，测试SFT和参考轨迹不可混入训练。55项回归测试通过。

固定任务评测示例（输出目录另选；不会自动训练）：

```powershell
python -m agent_order.evaluate --weight agent_order/artifacts/weights/full_sft_768.pth --tasks-file agent_order/artifacts/sft_v1_20261127/validation_tasks.jsonl --count 100 --output-dir agent_order/artifacts/w0_validation_v1 --device cuda
```

原30条开发基线与新留出集任务不同，必须重测同一固定任务后再比较W0和新SFT模型。

## SFT资源小试（2026-11-27）

小试入口 `python -m agent_order.sft_pilot --help`，仅在CUDA上运行，校验W0和数据SHA，
默认严格加载Dense W0并做20步全参数更新；在6GB RTX 3060 Laptop上，batch1、1536、
FP16 autocast实测峰值PyTorch分配1,633.68MiB，检查点strict reload成功。

固定的100条验证任务上，W0和20步权重均为0/100。小试权重100条均在第二轮
`get_order_detail` 调用时丢失必需的`order_id`。训练loss下降不能替代交互评测；
暂不启动完整SFT，先核对模板/标签对齐并做低LR、短步数对照。配置与解释见
`artifacts/sft_pilot_20261127/pilot_report.md`，原始记录与badcase保存在
`artifacts/w0_validation_sft_v1/`和`artifacts/sft_pilot_validation_v1/`。
