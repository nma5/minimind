"""Observation formatting changes representation only, and is auditable."""
import copy
import json
import unittest

from .run_candidate_robustness import formatted_observations, ObservationPolicy, paired_results


class RobustnessTests(unittest.TestCase):
    def test_changes_only_tool_whitespace_not_list_order(self):
        value = {"ok": True, "orders": [{"order_id": "O2", "product": "蓝色 外套"}, {"order_id": "O1"}]}
        messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "请求"},
                    {"role": "assistant", "content": '<tool_call>{"name": "list_orders", "arguments": {}}</tool_call>'},
                    {"role": "tool", "content": json.dumps(value, ensure_ascii=False)}]
        before = copy.deepcopy(messages)
        self.assertEqual(formatted_observations(messages, "spaced"), before)
        compact = formatted_observations(messages, "compact")
        self.assertEqual(compact[:-1], before[:-1])
        self.assertEqual(json.loads(compact[-1]["content"]), value)
        self.assertEqual([r["order_id"] for r in json.loads(compact[-1]["content"])["orders"]], ["O2", "O1"])
        self.assertIn("蓝色 外套", compact[-1]["content"])
        self.assertNotEqual(compact[-1]["content"], messages[-1]["content"])
        self.assertEqual(messages, before)

    def test_reject_unknown_format(self):
        with self.assertRaises(ValueError):
            formatted_observations([], "invalid")

    def test_wrapper_records_actual_input_and_passes_budgets(self):
        class Policy:
            def generate(self, messages, tools, *budgets):
                self.messages, self.tools, self.budgets = messages, tools, budgets
                return {"text": "answer"}
        policy = Policy()
        messages = [{"role": "tool", "content": '{"ok": true, "order_id": "O1"}'}]
        output = ObservationPolicy(policy, "compact").generate(messages, ["tool"], 256, 2048, 120)
        self.assertEqual(output["policy_input_messages"], policy.messages)
        self.assertEqual(policy.budgets, (256, 2048, 120))
        self.assertEqual(policy.tools, ["tool"])
        self.assertEqual(policy.messages[-1]["content"], '{"ok":true,"order_id":"O1"}')
        self.assertEqual(output["observation_format"], "compact")

    def test_paired_outcome_changes_not_confused_with_output_changes(self):
        def row(i, success, tokens):
            return {"task": {"task_id": str(i)}, "task_success": success,
                    "generations": [{"token_ids": [1]}, {"token_ids": tokens}]}
        result = paired_results([row(1, False, [2]), row(2, True, [3])],
                                [row(1, True, [3]), row(2, False, [2])])
        self.assertEqual(result["spaced_fail_compact_success"], ["1"])
        self.assertEqual(result["spaced_success_compact_fail"], ["2"])
        self.assertEqual(result["first_generation_token_differences"], 0)
        self.assertEqual(result["any_generation_token_differences"], 2)


if __name__ == "__main__":
    unittest.main()
