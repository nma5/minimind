"""Grouped counterfactual data changes only target request and list ordering."""
from collections import Counter
import unittest

from .run_disambiguation_experiment import grouped_examples
from .tasks import generate_tasks
from .replay import replay


class GroupedDataTest(unittest.TestCase):
    def test_both_target_dates_and_all_positions(self):
        parent = generate_tasks(3)[2]
        before = parent.to_dict()
        variants = list(grouped_examples(parent))
        self.assertEqual(len(variants), 12)
        targets = Counter(t.target_order for t, _ in variants)
        self.assertEqual(sorted(targets.values()), [6, 6])
        for target in targets:
            positions = Counter(p for t, p in variants if t.target_order == target)
            self.assertEqual(positions, {1: 2, 2: 2, 3: 2})
        for task, _ in variants:
            self.assertEqual(task.initial_state, parent.initial_state)
            self.assertIn(task.initial_state[task.target_order]["created_at"], task.prompt)
            self.assertTrue(replay(task)["task_success"])
        self.assertEqual(parent.to_dict(), before)

    def test_shipping_and_cancel_reference_trajectories(self):
        for parent in generate_tasks(3)[1:3]:
            for task, _ in grouped_examples(parent):
                self.assertEqual(task.intent, parent.intent)
                self.assertTrue(replay(task)["task_success"])
                self.assertEqual(task.query_timeouts, {})


if __name__ == "__main__":
    unittest.main()
