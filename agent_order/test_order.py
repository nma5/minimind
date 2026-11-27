"""Contract, state-isolation and verifier regression tests (stdlib unittest)."""
import copy
import unittest

from .environment import OrderEnvironment, validate_call
from .replay import replay
from .tasks import FAMILIES, call, generate_tasks, reference_plan
from .verifier import expected_final, verify


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.task = generate_tasks(3)[2]
        self.target = self.task.target_order
        self.env = OrderEnvironment(self.task.initial_state)

    def test_list_only_current_user(self):
        result = self.env.execute(call("list_orders"))
        self.assertEqual(len(result["orders"]), 3)
        self.assertNotIn("status", result["orders"][0])
        self.assertTrue(all(self.task.initial_state[o["order_id"]]["user_id"] == "U1" for o in result["orders"]))

    def test_detail_matches_state(self):
        result = self.env.execute(call("get_order_detail", order_id=self.target))
        self.assertEqual(result["status"], "paid")
        self.assertEqual(result["product"], self.task.initial_state[self.target]["product"])

    def test_shipping_by_state(self):
        expected = {"paid": "not_shipped", "shipped": "in_transit", "cancelled": "cancelled"}
        for status, shipping in expected.items():
            state = copy.deepcopy(self.task.initial_state)
            state[self.target]["status"] = status
            env = OrderEnvironment(state)
            self.assertEqual(env.execute(call("get_shipping_status", order_id=self.target))["shipping_status"], shipping)

    def test_cancel_changes_only_target(self):
        self.assertEqual(self.env.execute(call("cancel_order", order_id=self.target))["status"], "cancelled")
        expected = copy.deepcopy(self.task.initial_state)
        expected[self.target]["status"] = "cancelled"
        self.assertEqual(self.env.snapshot(), expected)

    def test_shipped_cannot_cancel(self):
        task = generate_tasks(4)[3]
        env = OrderEnvironment(task.initial_state)
        self.assertEqual(env.execute(call("cancel_order", order_id=task.target_order))["error"], "not_cancellable")
        self.assertEqual(env.snapshot(), task.initial_state)

    def test_duplicate_cancel_idempotent(self):
        self.env.execute(call("cancel_order", order_id=self.target))
        state = self.env.snapshot()
        self.assertEqual(self.env.execute(call("cancel_order", order_id=self.target))["status"], "already_cancelled")
        self.assertEqual(self.env.snapshot(), state)

    def test_cross_user_and_unknown_hidden(self):
        other = next(k for k, v in self.task.initial_state.items() if v["user_id"] == "U2")
        for name in ("get_order_detail", "get_shipping_status", "cancel_order"):
            for order_id in (other, "missing"):
                self.assertEqual(self.env.execute(call(name, order_id=order_id)), {"ok": False, "error": "order_not_found"})
        self.assertEqual(self.env.snapshot(), self.task.initial_state)

    def test_strict_argument_validation(self):
        for bad in (call("cancel_order"), call("cancel_order", order_id=123),
                    call("cancel_order", order_id=True), call("cancel_order", order_id=""),
                    call("cancel_order", order_id=self.target, user_id="U2"),
                    {"name": "cancel_order", "arguments": "{}"},
                    call("list_orders", order_id=self.target)):
            with self.subTest(call=bad):
                self.assertEqual(self.env.execute(bad)["error"], "invalid_arguments")
        self.assertEqual(self.env.snapshot(), self.task.initial_state)

    def test_invalid_shape_and_tool(self):
        for bad in (None, [], {"name": "cancel_order"}, {"name": 1, "arguments": {}},
                    {"name": [], "arguments": {}}, call("unknown")):
            with self.subTest(call=bad):
                self.assertIsNotNone(validate_call(bad))
                self.assertFalse(self.env.execute(bad)["ok"])

    def test_allowlist_is_enforced(self):
        env = OrderEnvironment(self.task.initial_state, allowed_tools={"list_orders"})
        self.assertEqual(env.execute(call("cancel_order", order_id=self.target))["error"], "tool_not_allowed")

    def test_query_timeout_retry_without_mutation(self):
        env = OrderEnvironment(self.task.initial_state, query_timeouts={"get_order_detail": 1})
        result = env.execute(call("get_order_detail", order_id=self.target))
        self.assertTrue(result["retryable"])
        self.assertFalse(result["side_effect"])
        self.assertEqual(env.snapshot(), self.task.initial_state)
        self.assertTrue(env.execute(call("get_order_detail", order_id=self.target))["ok"])

    def test_write_fault_injection_disallowed(self):
        for faults in ({"cancel_order": 1}, {"list_orders": -1}, {"list_orders": True}):
            with self.assertRaises(ValueError):
                OrderEnvironment(self.task.initial_state, query_timeouts=faults)

    def test_reset_restores_state_faults_and_log(self):
        env = OrderEnvironment(self.task.initial_state, query_timeouts={"list_orders": 1})
        env.execute(call("list_orders"))
        env.execute(call("cancel_order", order_id=self.target))
        env.reset()
        self.assertEqual(env.snapshot(), self.task.initial_state)
        self.assertEqual(env.events, [])
        self.assertEqual(env.execute(call("list_orders"))["error"], "temporary_timeout")

    def test_independent_copies(self):
        another = OrderEnvironment(self.task.initial_state)
        self.env.execute(call("cancel_order", order_id=self.target))
        self.assertEqual(another.snapshot(), self.task.initial_state)
        snapshot = self.env.snapshot()
        snapshot[self.target]["status"] = "paid"
        self.assertEqual(self.env.snapshot()[self.target]["status"], "cancelled")
        result = another.execute(call("list_orders"))
        result["orders"].clear()
        self.assertEqual(len(another.events[-1]["result"]["orders"]), 3)

    def test_invalid_initial_state(self):
        state = copy.deepcopy(self.task.initial_state)
        state[self.target]["status"] = "unknown"
        with self.assertRaises(ValueError):
            OrderEnvironment(state)


class TaskAndVerifierTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks()
        self.task = self.tasks[2]

    def test_deterministic_generation(self):
        self.assertEqual([t.to_dict() for t in self.tasks], [t.to_dict() for t in generate_tasks()])
        self.assertNotEqual(self.tasks[0].to_dict(), generate_tasks(seed=100)[0].to_dict())

    def test_six_balanced_families(self):
        self.assertEqual({f: sum(t.family == f for t in self.tasks) for f in FAMILIES}, {f: 5 for f in FAMILIES})

    def test_visible_description_uniquely_identifies_target(self):
        for task in self.tasks:
            order = task.initial_state[task.target_order]
            matches = [oid for oid, value in task.initial_state.items()
                       if value["user_id"] == task.user_id and value["product"] == order["product"]
                       and value["created_at"] == order["created_at"]]
            self.assertEqual(matches, [task.target_order])

    def test_public_input_excludes_hidden_state(self):
        messages, tools = self.task.public_messages()
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertNotIn(self.task.target_order, messages[-1]["content"])
        self.assertEqual(len(tools), 4)
        tools.clear()
        self.assertEqual(len(self.task.public_messages()[1]), 4)

    def test_all_30_references_pass(self):
        for task in self.tasks:
            with self.subTest(task=task.task_id):
                self.assertTrue(replay(task)["task_success"])

    def test_alternative_correct_path(self):
        self.assertTrue(replay(self.task, [call("cancel_order", order_id=self.task.target_order)])["task_success"])

    def test_false_success_rejected(self):
        self.assertFalse(replay(self.task, [], final_response=expected_final(self.task))["task_success"])

    def test_wrong_order_rejected(self):
        other = next(k for k, v in self.task.initial_state.items() if k != self.task.target_order and v["user_id"] == "U1")
        self.assertFalse(replay(self.task, [call("cancel_order", order_id=other)])["task_success"])

    def test_extra_state_change_rejected(self):
        record = replay(self.task)
        state = copy.deepcopy(record["final_state"])
        other = next(k for k in state if k != self.task.target_order)
        state[other]["product"] = "错误修改"
        self.assertFalse(verify(self.task, state, record["final_response"], "final_response")["task_success"])

    def test_wrong_response_rejected(self):
        response = expected_final(self.task)
        response["order_id"] = "wrong"
        self.assertFalse(replay(self.task, final_response=response)["task_success"])

    def test_queries_must_report_correct_data(self):
        for task in self.tasks[:2]:
            response = expected_final(task)
            response["data"] = {}
            self.assertFalse(replay(task, final_response=response)["task_success"])

    def test_reject_and_idempotent_success_without_write(self):
        for task in self.tasks[3:5]:
            record = replay(task)
            self.assertTrue(record["task_success"])
            self.assertEqual(record["final_state"], task.initial_state)

    def test_budget_exhaustion_fails(self):
        record = replay(self.tasks[5], max_calls=1)
        self.assertEqual(record["termination_reason"], "max_calls")
        self.assertEqual(len(record["events"]), 1)
        self.assertFalse(record["task_success"])

    def test_budget_exact_boundary_passes(self):
        self.assertTrue(replay(self.task, max_calls=len(reference_plan(self.task)))["task_success"])

    def test_replay_does_not_mutate_task(self):
        before = self.task.to_dict()
        replay(self.task)
        self.assertEqual(before, self.task.to_dict())


if __name__ == "__main__":
    unittest.main()
