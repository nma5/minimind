"""Scale-study nesting, balanced sampling, and fresh-validation exclusions."""
from collections import Counter
from itertools import islice
import unittest

from .build_sft import candidates, fingerprint, group_key, group_split
from .run_data_scale import balanced_prefix, fresh_validation, valid_request
from .tasks import generate_tasks, FAMILIES


class ScaleDataTest(unittest.TestCase):
    def test_date_replacement_does_not_cascade(self):
        for seed in (100300, 100524):
            tasks = list(islice(candidates(seed), 6))
            self.assertTrue(all(valid_request(t) for t in tasks))

    def test_balanced_prefix_is_nested(self):
        tasks = generate_tasks(60)
        ordered = balanced_prefix(tasks, 60)
        self.assertEqual(ordered[:12], balanced_prefix(tasks, 12))
        self.assertEqual(Counter(t.family for t in ordered[:12]), {f: 2 for f in FAMILIES})
        self.assertEqual({t.seed for t in ordered}, {t.seed for t in tasks})

    def test_fresh_validation_excludes_groups_and_requests(self):
        blocked = generate_tasks(30)
        new = fresh_validation(blocked, 12)
        self.assertEqual(len(new), 12)
        self.assertTrue(all(valid_request(t) and group_split(t) == "validation" for t in new))
        self.assertFalse({fingerprint(group_key(t)) for t in new} & {fingerprint(group_key(t)) for t in blocked})
        self.assertFalse({t.prompt for t in new} & {t.prompt for t in blocked})
        self.assertEqual(len({fingerprint(group_key(t)) for t in new}), 12)

    def test_prompt_date_mismatch_rejected(self):
        task = generate_tasks(3)[2]
        self.assertTrue(valid_request(task))
        task.prompt = task.prompt.replace(task.initial_state[task.target_order]["created_at"], "1900-01-01")
        self.assertFalse(valid_request(task))


if __name__ == "__main__":
    unittest.main()
