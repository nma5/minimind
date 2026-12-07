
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
