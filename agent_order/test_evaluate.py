"""Evaluator and protocol regression tests; scripted policies are not baselines."""
import json
import unittest

from .evaluate import BudgetExceeded, Limits, run_task
from .protocol import ProtocolError, parse_response
from .tasks import call, generate_tasks
from .verifier import expected_final
from .analyze_badcases import analyze


def tool_text(calls):
    return "".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls)


class ScriptPolicy:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []

    def generate(self, messages, tools, *budgets):
        self.inputs.append(messages)
        output = next(self.responses)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, dict):
            return output
        return {"text": output, "new_tokens": 1, "ended_eos": True}


class ProtocolTests(unittest.TestCase):
    def test_valid_calls_and_final(self):
        self.assertEqual(parse_response(tool_text([call("list_orders")]))[0], "calls")
        final = {"order_id": "O1", "outcome": "cancelled", "data": {}}
        self.assertEqual(parse_response(json.dumps(final)), ("final", final))

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ProtocolError, "duplicate_json_key"):
            parse_response('<tool_call>{"name":"x","name":"y","arguments":{}}</tool_call>')

    def test_malformed_and_mixed_calls(self):
        for text in ('<tool_call>{}', '<tool_call>[]</tool_call>',
                     '<tool_call>{"name":}</tool_call>', tool_text([call("list_orders")]) + "完成",
                     '<tool_call><tool_call>{}</tool_call></tool_call>'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                parse_response(text)

    def test_bad_final(self):
        for text in ("完成", "{}", "[]", '{"order_id":"O1","outcome":[],"data":{}}'):
            with self.subTest(text=text), self.assertRaises(ProtocolError):
                parse_response(text)

    def test_think_block(self):
        self.assertEqual(parse_response("<think>检查</think>" + tool_text([call("list_orders")]))[0], "calls")
        with self.assertRaisesRegex(ProtocolError, "unclosed_think"):
            parse_response("<think>未结束")


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.task = generate_tasks(3)[2]
        self.cancel = call("cancel_order", order_id=self.task.target_order)
        self.final = json.dumps(expected_final(self.task))

    def test_success_and_public_inputs(self):
        policy = ScriptPolicy([tool_text([self.cancel]), self.final])
        record = run_task(self.task, policy, Limits())
        self.assertTrue(record["task_success"])
        first_input = json.dumps(policy.inputs[0], ensure_ascii=False)
        self.assertNotIn(self.task.target_order, first_input)
        self.assertNotIn("target_order", first_input)
        self.assertEqual(record["events"][0]["result"]["status"], "cancelled")

    def test_false_success(self):
        record = run_task(self.task, ScriptPolicy([self.final]), Limits())
        self.assertFalse(record["task_success"])
        self.assertEqual(record["first_error"]["type"], "state_mismatch")

    def test_atomic_validation(self):
        output = tool_text([self.cancel, call("unknown")])
        record = run_task(self.task, ScriptPolicy([output]), Limits())
        self.assertEqual(record["termination_reason"], "invalid_tool_call")
        self.assertEqual(record["events"], [])
        self.assertEqual(record["final_state"], self.task.initial_state)

    def test_atomic_budget(self):
        output = tool_text([self.cancel, call("list_orders")])
        record = run_task(self.task, ScriptPolicy([output]), Limits(max_calls=1))
        self.assertEqual(record["termination_reason"], "max_calls")
        self.assertEqual(record["events"], [])

    def test_protocol_error_and_truncation(self):
        record = run_task(self.task, ScriptPolicy(["无法处理"]), Limits())
        self.assertEqual(record["termination_reason"], "protocol_error")
        record = run_task(self.task, ScriptPolicy([{
            "text": tool_text([self.cancel]), "new_tokens": 2, "ended_eos": False}]), Limits())
        self.assertEqual(record["termination_reason"], "generation_truncated")
        self.assertEqual(record["events"], [])

    def test_context_budget(self):
        record = run_task(self.task, ScriptPolicy([BudgetExceeded("context_budget")]), Limits())
        self.assertEqual(record["termination_reason"], "context_budget")

    def test_total_token_budget(self):
        record = run_task(self.task, ScriptPolicy([tool_text([call("list_orders")])]),
                          Limits(max_total_new_tokens=1))
        self.assertEqual(record["termination_reason"], "total_token_budget")

    def test_max_turns(self):
        record = run_task(self.task, ScriptPolicy([tool_text([call("list_orders")])]), Limits(max_turns=1))
        self.assertEqual(record["termination_reason"], "max_turns")

    def test_timeout_no_execution(self):
        record = run_task(self.task, ScriptPolicy([{
            "text": tool_text([self.cancel]), "new_tokens": 2, "ended_eos": True, "timed_out": True}]), Limits())
        self.assertEqual(record["termination_reason"], "timeout")
        self.assertEqual(record["events"], [])

    def test_invalid_limits(self):
        for kwargs in ({"max_turns": 0}, {"max_calls": True}, {"max_seconds": -1}):
            with self.assertRaises(ValueError):
                Limits(**kwargs)

    def test_analysis_uses_error_turn_and_preserves_score(self):
        policy = ScriptPolicy([tool_text([call("list_orders")]), "订单已取消。"])
        record = run_task(self.task, policy, Limits())
        report = analyze([record])
        self.assertEqual(report["successes"], 0)
        self.assertEqual(report["executed_calls"], 1)
        self.assertEqual(report["examples"][0]["error_turn_output"], "订单已取消。")
        self.assertEqual(report["output_diagnostics_not_success_metrics"]["schema_valid_call_blocks"], 1)


if __name__ == "__main__":
    unittest.main()
