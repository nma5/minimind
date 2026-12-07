"""Check that accumulation preserves the full-batch supervised-token objective."""
import unittest
import torch
from torch.nn import functional as F


class AccumulationTest(unittest.TestCase):
    def test_unequal_supervision_produces_same_gradient(self):
        torch.manual_seed(42)
        inputs = torch.randn(4, 6, 3, dtype=torch.float64)
        labels = torch.tensor([[0, -100, -100, -100, -100, -100],
                               [1, 2, 0, 1, 2, 0], [2, 1, -100, -100, -100, -100],
                               [0, 2, 1, 0, -100, -100]])
        weight = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
        target_grad = torch.autograd.grad(F.cross_entropy((inputs @ weight).flatten(0, 1),
                                                        labels.flatten()), weight)[0]
        count = int((labels != -100).sum())
        for micro_batch in (1, 2, 4):
            weight.grad = None
            for x, y in zip(inputs.split(micro_batch), labels.split(micro_batch)):
                loss = F.cross_entropy((x @ weight).flatten(0, 1), y.flatten())
                (loss * (int((y != -100).sum()) / count)).backward()
            torch.testing.assert_close(weight.grad, target_grad, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
