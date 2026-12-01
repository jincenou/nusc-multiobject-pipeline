from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_edit_composition import blend_edit_background


class LocalBackgroundTests(unittest.TestCase):
    def test_noop_is_bitwise_exact_at_soft_boundary(self):
        generator = torch.Generator().manual_seed(20261125)
        reference = torch.rand((180, 320, 3), generator=generator)
        envelope = torch.rand((180, 320), generator=generator)
        old = reference * envelope[..., None] + reference * (1-envelope[..., None])
        self.assertFalse(torch.equal(old, reference))
        self.assertTrue(torch.equal(blend_edit_background(reference, reference, envelope), reference))

    def test_exact_endpoints_and_real_changes_preserved(self):
        reference = torch.tensor([[[.123, .456, .789]]]).expand(1, 3, 3)
        removed = torch.tensor([[[.92, .81, .73]]]).expand(1, 3, 3)
        envelope = torch.tensor([[0., .5, 1.]])
        result = blend_edit_background(reference, removed, envelope)
        self.assertTrue(torch.equal(result[:, 0], reference[:, 0]))
        self.assertTrue(torch.equal(result[:, 2], removed[:, 2]))
        torch.testing.assert_close(result[:, 1], (reference[:, 1]+removed[:, 1])*.5)
        self.assertFalse(torch.equal(result, reference))


if __name__ == '__main__':
    unittest.main()
