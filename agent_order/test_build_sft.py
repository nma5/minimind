"""Replay/export/split contract checks; no learned policy involved."""
import copy
import unittest

from .build_sft import audit_splits, export_sample, fingerprint, group_key, group_split, select_tasks
from .protocol import PROTOCOL, parse_response
from .tasks import generate_tasks
from dataset.lm_dataset import post_processing_chat


class DataTests(unittest.TestCase):
    def test_think_preprocessing_can_be_held_aligned_with_evaluation(self):
        prompt = "<think>\n\n</think>\n\nanswer"
        self.assertEqual(post_processing_chat(prompt, remove_empty_think=False), prompt)
        self.assertEqual(post_processing_chat(prompt, remove_empty_think=True), "answer")

    def test_all_families_replayed_and_exported(self):
        for task in generate_tasks(6):
            with self.subTest(family=task.family):
                sample, record = export_sample(task)
                self.assertEqual(set(sample), {"conversations"})
                messages = sample["conversations"]
                self.assertIn(PROTOCOL, messages[0]["content"])
                self.assertIsInstance(messages[0]["tools"], str)
                self.assertEqual(parse_response(messages[-1]["content"]), ("final", record["final_response"]))
                self.assertEqual(sum(m["role"] == "tool" for m in messages), len(record["events"]))
                self.assertNotIn("initial_state", messages[0]["content"])

    def test_timeout_is_real_observation(self):
        sample, record = export_sample(generate_tasks(6)[5])
        self.assertEqual(record["events"][0]["result"]["error"], "temporary_timeout")
        self.assertIn("temporary_timeout", sample["conversations"][3]["content"])

    def test_repeat_generation_deterministic(self):
        counts = {"train": 12, "validation": 6, "test": 6}
        a, b = select_tasks(counts), select_tasks(counts)
        self.assertEqual({k: [t.to_dict() for t in v] for k, v in a.items()},
                         {k: [t.to_dict() for t in v] for k, v in b.items()})
        self.assertTrue(all(not any(v.values()) for v in audit_splits(a).values()))
        for split, tasks in a.items():
            self.assertEqual(len(tasks), counts[split])
            self.assertTrue(all(group_split(t) == split for t in tasks))

    def test_baseline_groups_excluded(self):
        baseline = {fingerprint(group_key(t)) for t in generate_tasks(30, 42)}
        splits = select_tasks({"train": 12, "validation": 6, "test": 6})
        self.assertTrue(all(fingerprint(group_key(t)) not in baseline for ts in splits.values() for t in ts))

    def test_group_ignores_fault_and_state(self):
        original = generate_tasks(3)[2]
        changed = copy.deepcopy(original)
        changed.initial_state[changed.target_order]["status"] = "shipped"
        changed.query_timeouts = {"list_orders": 1}
        self.assertEqual(group_key(original), group_key(changed))
        self.assertEqual(group_split(original), group_split(changed))

    def test_leakage_rejected(self):
        task = generate_tasks(1)[0]
        with self.assertRaises(ValueError):
            audit_splits({"train": [task], "test": [copy.deepcopy(task)]})

    def test_full_scale_split_has_no_prompt_id_collisions(self):
        splits = select_tasks({"train": 1000, "validation": 100, "test": 200})
        checks = audit_splits(splits)
        self.assertTrue(all(not any(v.values()) for v in checks.values()))

    def test_export_is_deterministic(self):
        task = generate_tasks(3)[2]
        self.assertEqual(export_sample(task), export_sample(task))

    def test_export_does_not_mutate_task(self):
        task = generate_tasks(3)[2]
        before = task.to_dict()
        export_sample(task)
        self.assertEqual(before, task.to_dict())


if __name__ == "__main__":
    unittest.main()
