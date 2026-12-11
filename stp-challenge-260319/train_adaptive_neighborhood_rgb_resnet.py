#!/usr/bin/env python3
"""Training entry point for adaptive neighborhood STP model with RGB patch ResNet HE branch."""

from experiments.rgb_resnet.experiment_config import build_final_training_config, parse_training_args
from experiments.rgb_resnet.runner import run_training_pipeline


def main():
    args = parse_training_args()
    config = build_final_training_config(args)
    run_training_pipeline(config)


if __name__ == "__main__":
    main()
