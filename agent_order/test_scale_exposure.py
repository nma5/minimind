"""Verify actual sample-index audit, including epoch boundaries and repeats."""
import unittest
import torch
from torch.utils.data import TensorDataset, DataLoader

from .sft_pilot import IndexedDataset
from .run_data_scale_full_epoch import exposure_audit


class ExposureTests(unittest.TestCase):
    def test_indexed_dataset_preserves_inputs_and_labels(self):
        data = TensorDataset(torch.arange(8).reshape(4, 2), torch.arange(8, 16).reshape(4, 2))
        indexed = IndexedDataset(data)
        self.assertEqual(len(indexed), 4)
        x, y, i = indexed[2]
        torch.testing.assert_close(x, data[2][0])
        torch.testing.assert_close(y, data[2][1])
        self.assertEqual(i, 2)

    def test_shuffled_actual_indices_cover_every_epoch(self):
        data = TensorDataset(torch.arange(8).reshape(4, 2), torch.arange(8).reshape(4, 2))
        loader = DataLoader(IndexedDataset(data), batch_size=2, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        indices = [i for _ in range(3) for _, _, batch in loader for i in batch.tolist()]
        report = exposure_audit(indices, 4, 12)
        self.assertEqual(report["complete_epochs"], 3)
        self.assertEqual(report["unique_examples"], 4)
        self.assertEqual(report["min_repeats"], 3)

    def test_epoch_missing_sample_rejected(self):
        with self.assertRaises(AssertionError):
            exposure_audit([0, 1, 2, 0, 3, 1, 2, 3], 4, 8)


if __name__ == "__main__":
    unittest.main()
