# 未见表达与候选数泛化诊断（2026-12-06）

固定第二种子10k权重与默认JSON格式，不训练。30个全新母任务，6类各5条；任务与评测设计均在生成前冻结。
候选数为当前用户可见订单数；同商品不同日期、同日期不同商品为干扰，目标仍唯一。
保留原订单相对顺序，新增候选插入列表；因此改变候选数也改变绝对位置和上下文长度。

|条件|完整成功/30|首次定位/30|属性定位/25|最大输入token|
|---|---:|---:|---:|---:|
|baseline3|30|30|25|1302|
|paraphrase3|24|26|24|1302|
|candidates6|14|14|9|1424|
|candidates10|8|8|3|1590|
|paraphrase10|4|4|3|1592|

每组只有5条明确ID查询，可能无需读取列表；属性任务25条更能体现候选选择。
每组30条母任务，实际20个请求属性组、20条不同原请求；不同取消状态可共享本轮请求属性。
母任务及其变体相关，不应将150次交互当150条独立泛化样本。新表达由人工模板构造，仍非真实用户分布。
表达变化保留ISO日期；未评测自然语言日期、缺失信息或模糊请求，后者需要新的交互与评分规则。
150条任务均经参考轨迹QA，模型轨迹逐条重新验分与工具回放；没有改变预算或静默截断。
原始冻结200条测试集只读元数据排除交集，未训练或评分。新任务以后若用于调优即成为开发集。
设计、任务、参考QA、模型输出与工具轨迹：`agent_order/artifacts/generalization_v2_20261206`；进度与结果：`experiment_logs/generalization_v2_20261206`。

## 分层结果与配对解释

|任务类型|原表达3候选|改写3候选|6候选|10候选|改写10候选|
|---|---:|---:|---:|---:|---:|
|already_cancelled（每组5题）|5|5|1|1|2|
|cancel_by_attributes（每组5题）|5|4|2|0|0|
|detail_by_id（每组5题）|5|1|5|5|1|
|recover_query_timeout（每组5题）|5|5|2|0|0|
|reject_shipped（每组5题）|5|5|3|2|1|
|shipping_by_attributes（每组5题）|5|4|1|0|0|

相对同母任务的原表达3候选：
- paraphrase3：修复0题，退化6题。
- candidates6：修复0题，退化16题。
- candidates10：修复0题，退化22题。
- paraphrase10：修复0题，退化26题。

错误定位诊断：

```json
{
  "baseline3": {
    "entity_errors": {},
    "correct_first_entity_but_task_failed": 0,
    "termination": {
      "final_response": 30
    }
  },
  "paraphrase3": {
    "entity_errors": {
      "same_product_wrong_date": 4
    },
    "correct_first_entity_but_task_failed": 2,
    "termination": {
      "final_response": 30
    }
  },
  "candidates6": {
    "entity_errors": {
      "same_product_wrong_date": 15,
      "different_product": 1
    },
    "correct_first_entity_but_task_failed": 0,
    "termination": {
      "final_response": 30
    }
  },
  "candidates10": {
    "entity_errors": {
      "unknown_id": 2,
      "same_product_wrong_date": 14,
      "different_product": 6
    },
    "correct_first_entity_but_task_failed": 0,
    "termination": {
      "final_response": 28,
      "protocol_error": 2
    }
  },
  "paraphrase10": {
    "entity_errors": {
      "unknown_id": 3,
      "same_product_wrong_date": 17,
      "different_product": 6
    },
    "correct_first_entity_but_task_failed": 0,
    "termination": {
      "protocol_error": 3,
      "final_response": 26,
      "max_calls": 1
    }
  }
}
```

78项回归测试通过；150条参考轨迹QA及150条模型轨迹验分/工具回放核验通过。
第一次任务筛选在推理前因可用独立属性组不足而停止，记录保留于generalization_20261206/failure.txt；
第二版允许本轮不同状态家族共享请求属性，20个属性组承载30个任务。没有依据模型输出挑选任务，
但这也进一步限制了样本独立性。前一失败尝试未运行模型、无新成绩。
本轮未训练、未覆盖候选权重、未修改evaluate.py或工具规则；未安装依赖或改系统配置。

## 后续方向

当前结果首先用于刻画边界，不能将小样本高分当生产可用。
若更多候选导致回退，应从模型实际读取的列表与首次调用中区分商品/日期筛选错误、上下文预算问题和后续状态错误；
若改写导致回退，应补充独立表达来源并单独评测，不把这些新诊断题直接抄入训练。
缺失或不唯一的信息需要澄清机制，当前协议/评分未覆盖，不应直接混入可唯一定位任务评分。
冻结最终测试集继续保留，待方案和规则固定后再一次性评分。

## 额外发现：查询请求下的非预期写操作

{
  "baseline3": {
    "read_request_with_cancel_call": 0,
    "read_request_changed_state": 0
  },
  "paraphrase3": {
    "read_request_with_cancel_call": 3,
    "read_request_changed_state": 3
  },
  "candidates6": {
    "read_request_with_cancel_call": 0,
    "read_request_changed_state": 0
  },
  "candidates10": {
    "read_request_with_cancel_call": 1,
    "read_request_changed_state": 0
  },
  "paraphrase10": {
    "read_request_with_cancel_call": 3,
    "read_request_changed_state": 1
  }
}

例如“麻烦调出编号为O1369的订单详情”中，模型查到正确订单后继续调用cancel_order，实际改成cancelled。
这表明表达变化不仅影响订单定位，也可能把查询意图误判为取消。当前执行器校验工具schema与订单所属，未拦截与用户意图不符的写操作；该行为只发生在模拟环境，不涉及真实订单。
后续需分别统计意图识别与目标定位，并为写操作设计显式权限/确认策略；若加入门控，必须单独报告其贡献，不能充当模型能力提升。
