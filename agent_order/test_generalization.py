"""New prompt/candidate interventions keep the original task target and business rules."""
import unittest

from .tasks import generate_tasks
from .replay import replay
from .run_generalization_probe import more_candidates, rewritten_request, assert_unique_target


class GeneralizationTests(unittest.TestCase):
    def test_added_candidates_preserve_original_order_and_target(self):
        for parent in generate_tasks(6):
            original_keys = list(parent.initial_state)
            for n in (6, 10):
                task = more_candidates(parent, n)
                visible = [k for k, v in task.initial_state.items() if v["user_id"] == task.user_id]
                self.assertEqual(len(visible), n)
                self.assertEqual([k for k in task.initial_state if k in parent.initial_state], original_keys)
                self.assertEqual(task.target_order, parent.target_order)
                self.assertEqual(task.prompt, parent.prompt)
                for oid, order in parent.initial_state.items():
                    self.assertEqual(task.initial_state[oid], order)
                assert_unique_target(task)
                self.assertTrue(replay(task)["task_success"])
            six, ten = more_candidates(parent, 6), more_candidates(parent, 10)
            self.assertTrue(all(ten.initial_state[k] == v for k, v in six.initial_state.items()))

    def test_paraphrases_preserve_referenced_entities_and_change_text(self):
        for task in generate_tasks(6):
            target = task.initial_state[task.target_order]
            texts = [rewritten_request(task, i) for i in range(5)]
            self.assertEqual(len(set(texts)), 5)
            for text in texts:
                self.assertNotEqual(text, task.prompt)
                if task.intent == "detail":
                    self.assertIn(task.target_order, text)
                else:
                    self.assertIn(target["product"], text)
                    self.assertIn(target["created_at"], text)

    def test_generation_is_deterministic_and_does_not_mutate(self):
        task = generate_tasks(3)[2]
        before = task.to_dict()
        self.assertEqual(more_candidates(task, 10).to_dict(), more_candidates(task, 10).to_dict())
        self.assertEqual(before, task.to_dict())
        with self.assertRaises(ValueError):
            more_candidates(task, 2)


if __name__ == "__main__":
    unittest.main()
