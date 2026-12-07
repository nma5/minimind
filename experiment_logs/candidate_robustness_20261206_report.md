# 候选权重稳健性诊断（2026-12-06）

固定第二种子10k权重，无训练、不改提示词、协议、工具语义或解码预算。
对200条开发验证题与120条列表排列变体分别测试原带空格工具JSON和紧凑工具JSON，共640次完整交互。

|工具观察格式|旧验证/100|新验证/100|排列诊断/120|首次定位/120|全部排列正确母题/20|选择随排列变化母题/20|
|---|---:|---:|---:|---:|---:|---:|
|spaced|98|100|119|119|19|1|
|compact|99|100|119|119|19|1|

配对格式变化：
```json
{
  "validation200": {
    "spaced_fail_compact_success": [
      "validation_100563_recover_query_timeout"
    ],
    "spaced_success_compact_fail": [],
    "first_generation_token_differences": 0,
    "any_generation_token_differences": 1
  },
  "permutation120": {
    "spaced_fail_compact_success": [],
    "spaced_success_compact_fail": [],
    "first_generation_token_differences": 0,
    "any_generation_token_differences": 0
  }
}
```

原格式重复评测与上一轮输出差异：
```json
{
  "spaced_fail_compact_success": [],
  "spaced_success_compact_fail": [],
  "first_generation_token_differences": 0,
  "any_generation_token_differences": 0
}
```

所有320个任务/变体先经参考轨迹回放；640份模型轨迹均重新验分、重放工具，输入工具观察仅改空格且语义保持一致。
模型实际接收的每轮messages完整写入generations.policy_input_messages，便于审计不同格式的输入。
未使用封存测试集；两份验证集已参与开发，顺序变体相关，不能作为独立测试或真实业务成绩。
若紧凑格式更好也只是改变了推理条件，不能冒充模型训练提升；默认评测实现保持不变。
配置和全部轨迹：`agent_order/artifacts/candidate_robustness_20261206`；可读进度和结果：`experiment_logs/candidate_robustness_20261206`。

## 结果解释与下一步

原格式重复评测：输出token轨迹变化0/200；首次生成变化0/200。
同一权重在本次环境中重现上一轮200条输出，98/100与100/100可以复现；这不等于训练过程跨seed稳定。

目标位置分层成功数：

|格式|位置1/40|位置2/40|位置3/40|
|---|---:|---:|---:|
|spaced|40|40|39|
|compact|40|40|39|

与旧57模型的诊断成绩对照：旧模型83/120、全部排列均成功3/20；当前模型结果见主表。
两模型训练数据和预算都不同，这只是能力演变对照，不是单一改动消融。

- validation200：改紧凑JSON后修复1题，退化0题；完整输出发生变化1题。
- permutation120：改紧凑JSON后修复0题，退化0题；完整输出发生变化0题。

此轮无训练、无新模型权重，也未改变默认evaluate.py。若两种JSON分数有差异，报告为输入格式敏感性，
不替换已有基准分数，更不能声称获得了训练收益。更短输入可能改变预算余量，本次每轮input_tokens全部保留。
640次完整交互均经独立验分与工具状态回放；320个任务参考轨迹QA通过，75项回归测试通过。
JSON字符串内部空格、键值与列表顺序保持一致；每轮真实模型输入已留存。无依赖安装或系统配置修改。
当前模型作为开发候选保留，尚未通过最终测试或真实业务验证。
下一阶段应固定模型、工具观察格式和评测规则，再建未见表达、更多候选、缺失信息等专项场景；
当前验证集已反复用于开发，不再适合声称独立泛化确认。封存测试集本轮未使用。
