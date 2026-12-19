"""Check Grad-CAM independently of the local CIFAR-10 files and checkpoint."""

import unittest

import torch
from torch import nn

from scripts.report_gradcam import gradcam


class GradCAMTests(unittest.TestCase):
    def setUp(self):
        # The same global average pooling and linear head as CifarResNet.
        self.model = nn.Sequential()
        self.model.add_module("stage3", nn.Identity())
        self.model.add_module("pool", nn.AdaptiveAvgPool2d(1))
        self.model.add_module("flatten", nn.Flatten())
        self.model.add_module("classifier", nn.Linear(2, 2, bias=False))
        with torch.no_grad():
            self.model.classifier.weight.copy_(torch.tensor([[2., -1.], [-1., 1.]]))
        self.model.eval()

    def test_predicted_logit_relu_and_individual_normalization(self):
        features = torch.tensor([
            [[[2., 1.], [0., 0.]], [[0., 0.], [1., 0.]]],
            [[[0., 1.], [0., 1.]], [[0., 4.], [1., 0.]]],
        ], requires_grad=True)
        logits, maps = gradcam(self.model, features)
        self.assertEqual(logits.argmax(1).tolist(), [0, 1])
        # The predicted classes have different weights and different positive peaks.
        torch.testing.assert_close(maps, torch.tensor([
            [[1., .5], [0., 0.]],
            [[0., 1.], [1 / 3, 0.]],
        ]))
        self.assertIsNone(self.model.classifier.weight.grad)
        self.assertIsNone(features.grad)

    def test_zero_map_cannot_be_normalized(self):
        with self.assertRaisesRegex(ValueError, "positive Grad-CAM peak"):
            gradcam(self.model, torch.zeros(1, 2, 2, 2, requires_grad=True))


if __name__ == "__main__":
    unittest.main()
