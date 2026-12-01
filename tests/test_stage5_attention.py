"""Catch reversed rollout multiplication and accidental omission of the residual path."""

import unittest

import torch

from scripts.stage5 import attention_maps


class AttentionRolloutTests(unittest.TestCase):
    def test_rollout_follows_layers_with_residual_and_drops_class_token(self):
        # The first layer sends every token to patch 1, the second sends them to patch 2.
        weights = torch.tensor([[[[[0., 1., 0.], [0., 1., 0.], [0., 1., 0.]]]],
                                [[[[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]]]]])
        direct, rollout = attention_maps(weights, (1, 2))
        torch.testing.assert_close(direct, torch.tensor([[[0., 1.]]]))
        torch.testing.assert_close(rollout, torch.tensor([[[2 / 3, 1 / 3]]]))

    def test_multiple_heads_and_images_keep_uniform_attention_uniform(self):
        weights = torch.full((4, 2, 3, 5, 5), 0.2)
        direct, rollout = attention_maps(weights, (2, 2))
        for values in (direct, rollout):
            torch.testing.assert_close(values, torch.full((2, 2, 2), 0.25))


if __name__ == "__main__":
    unittest.main()
