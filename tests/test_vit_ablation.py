"""The position ablation must preserve the paired initialization and random stream."""

import unittest

import torch

from src.vit import VisionTransformer


class PositionAblationTests(unittest.TestCase):
    def test_disabled_matches_zero_positions_with_identical_shared_weights(self):
        args = dict(image_size=8, patch_size=4, embed_dim=16, depth=1, num_heads=2)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            enabled = VisionTransformer(**args).eval()
            next_draw = torch.rand(3)
            torch.manual_seed(17)
            disabled = VisionTransformer(**args, use_positional_embedding=False).eval()
            torch.testing.assert_close(torch.rand(3), next_draw, rtol=0, atol=0)

            shared = dict(enabled.state_dict())
            shared.pop("position_embedding")
            torch.testing.assert_close(disabled.state_dict(), shared, rtol=0, atol=0)
            enabled.position_embedding.zero_()
            images = torch.randn(2, 3, 8, 8)
            torch.testing.assert_close(disabled(images), enabled(images), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
