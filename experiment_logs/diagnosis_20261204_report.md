# Agent控制变量诊断（2026-12-04）

使用57/100基线，无训练，验证集固定规则选题，未触碰冻结测试集。
列表实验20个属性任务×6种排列；状态实验12个取消任务×3种状态，另强制正确查询后单步测决策。
所有156条完整任务变体的参考轨迹均回放通过。条件决策使用真实只读查询观察，强制前缀不计模型能力。

```json
{
  "permutations": {
    "tasks": 120,
    "successes": 83,
    "correct_first_entity": 83,
    "missing_first_entity": 0,
    "by_target_position": {
      "1": {
        "tasks": 40,
        "correct_first_entity": 23,
        "successes": 23
      },
      "2": {
        "tasks": 40,
        "correct_first_entity": 27,
        "successes": 27
      },
      "3": {
        "tasks": 40,
        "correct_first_entity": 33,
        "successes": 33
      }
    },
    "parents_with_entity_choice_changed": 16,
    "parents_all_variants_success": 3
  },
  "status": {
    "paid": {
      "tasks": 12,
      "full_successes": 6,
      "correct_first_entity": 6,
      "conditional_next_decision_correct": 12
    },
    "shipped": {
      "tasks": 12,
      "full_successes": 6,
      "correct_first_entity": 6,
      "conditional_next_decision_correct": 12
    },
    "cancelled": {
      "tasks": 12,
      "full_successes": 6,
      "correct_first_entity": 6,
      "conditional_next_decision_correct": 12
    }
  }
}
```

注意：first_entity只统计第一次非list工具的order_id；后续纠错/改错需要查原始轨迹。
条件决策并非端到端成功：paid要求正确cancel；其他状态接受正确final或对同一订单的取消（可获拒绝/幂等）。
相关变体不能当独立样本统计显著性，也不能将强制正确检索的结果解读为原模型成功率。
完整任务、输出token、工具事件、最终状态与配置均保存在 `agent_order/artifacts/diagnosis_20261204`。

## 诊断结论

本轮未训练或修改基线权重。

- 列表20个母任务×6种排列：83/120完整成功；首次目标正确也为83/120。
- 逐条核对后，首次目标正确与完整成功不一致的变体数为0。
- 16/20母任务会随列表顺序改变首次选择的订单；仅3/20在全部排列下成功。
- 目标位于第1/2/3位置时分别成功23/40、27/40、33/40，提示顺序敏感，不能仅凭此认定总是选最后一个。
- 错误选择类型：{"same_product_wrong_date": 33, "different_product": 3, "unknown_or_missing": 1}。
- 12个状态母任务中12个改变状态后首次目标保持不变；paid/shipped/cancelled均6/12完整成功。
- 强制正确只读查询前缀后，各状态下一步决策均12/12满足诊断规则；这是条件单步决策，不是36/36端到端成功。
- 条件生成类型：{"paid": {"calls": 12}, "shipped": {"final": 12}, "cancelled": {"final": 12}}。

结论：这批诊断题中首先应处理商品+日期的目标定位和列表顺序鲁棒性，不能继续笼统把失败归因为状态推理差。
强制前缀同时消除了错误目标和错误历史，不能据此证明一般状态判断已解决；仅有12个母任务，也不能外推真实业务。

下一步可从训练划分构建成组反事实数据：同一订单集合改变排列、同商品换目标日期、同日期换目标商品，
保持工具schema与评分标准一致，并保留原始数据回放对照。先看目标定位正确率，再看完整任务成功率。
60项回归测试通过；完整156个任务变体均已执行参考轨迹QA，另有36次强制检索后的模型单步决策。
