"""Diagnostic interventions preserve the task and clearly separate forced reads."""
import copy
import json
import unittest

from .diagnose_order_agent import conditional_decision, permuted_tasks
from .replay import replay
from .tasks import call, generate_tasks


class DiagnosticsTest(unittest.TestCase):
    def test_permutations_only_change_order_and_id(self):
        task = generate_tasks(3)[2]
        before = task.to_dict()
        variants = list(permuted_tasks(task))
        self.assertEqual(len(variants), 6)
        self.assertEqual([p for _, p in variants].count(1), 2)
        self.assertEqual([p for _, p in variants].count(2), 2)
        self.assertEqual([p for _, p in variants].count(3), 2)
        for variant, _ in variants:
            self.assertEqual(variant.initial_state, task.initial_state)
            self.assertEqual(variant.prompt, task.prompt)
            self.assertTrue(replay(variant)["task_success"])
        self.assertEqual(before, task.to_dict())

    def test_counterfactual_status_still_has_correct_reference(self):
        task = generate_tasks(3)[2]
        for status in ("paid", "shipped", "cancelled"):
            variant = copy.deepcopy(task)
            variant.initial_state[variant.target_order]["status"] = status
            self.assertTrue(replay(variant)["task_success"])

    def test_forced_prefix_is_observed_and_no_write_executed(self):
        task = generate_tasks(3)[2]
        class Policy:
            def generate(self, messages, tools, *args):
                observation = json.loads(messages[-1]["content"])
                self.asserted_oid = observation["order_id"]
                return {"text": "<tool_call>" + json.dumps(call("cancel_order", order_id=observation["order_id"])) + "</tool_call>",
                        "ended_eos": True}
        policy = Policy()
        result = conditional_decision(task, policy)
        self.assertTrue(result["next_decision_correct"])
        self.assertEqual(policy.asserted_oid, task.target_order)
        self.assertEqual([e["call"]["name"] for e in result["forced_events"]], ["list_orders", "get_order_detail"])
        self.assertEqual(task.initial_state[task.target_order]["status"], "paid")
        self.assertTrue(all(e["before"] == e["after"] for e in result["forced_events"]))


if __name__ == "__main__":
    unittest.main()
