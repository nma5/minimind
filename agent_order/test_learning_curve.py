"""Token-span partition checks for the learning-curve diagnostic."""
import unittest
from .run_learning_curve import id_positions


class IdSpanTest(unittest.TestCase):
    def test_only_field_values_not_keys_or_other_fields(self):
        prompt = '{"order_id":"O1234","outcome":"cancelled","data":{"order_id": "O5678"}}'
        offsets = [(i, i+1) for i in range(len(prompt))]
        mask = id_positions(prompt, offsets)
        self.assertEqual("".join(c for c, marked in zip(prompt, mask) if marked), "O1234O5678")

    def test_overlapping_boundary_token_included(self):
        prompt = '{"order_id":"O1234"}'
        start = prompt.index("O1234")
        self.assertEqual(id_positions(prompt, [(0, 0), (start-2, start+1), (start+5, start+6)]), [False, True, False])


if __name__ == "__main__":
    unittest.main()
