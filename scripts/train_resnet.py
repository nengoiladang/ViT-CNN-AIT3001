"""Run the CIFAR-10 ResNet pilot through the shared trainer."""

from scripts.train import main as train
from scripts.train import run_epoch


def main():
    train(fixed_model="resnet")


if __name__ == "__main__":
    main()
