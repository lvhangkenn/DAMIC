#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arguments module for DAMIC.
"""

import argparse


def get_args():
    parser = argparse.ArgumentParser(description="DAMIC pre-training / fine-tuning (no YAML)")

    # Runtime / IO
    parser.add_argument("--gpu-id", type=int, default=0, help="Which GPU to use (default: 0)")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of data loader workers")
    parser.add_argument("--no-print", action="store_true", default=False, help="Disable progress bar/log prints")
    parser.add_argument("--dataset", type=str, default="pretrain", help="Dataset name")
    parser.add_argument("--model-path", type=str, default="pretrain.pt", help="Path to save/load model checkpoint")

    # Model
    parser.add_argument("--drop-ratio", type=float, default=0.5, help="Dropout ratio")
    parser.add_argument(
        "--emb-dim",
        type=int,
        default=300,
        help="Shared latent/projector embedding dimension",
    )

    # Context graph
    parser.add_argument("--walk-length", type=int, default=4, help="Context walk length")
    parser.add_argument("--threshold", type=float, default=0.8, help="Similarity threshold for context graph")

    # Optimization
    parser.add_argument("--batch-size", type=int, default=5120, help="Batch size")
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--wdecay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    parser.add_argument("--initw-name", type=str, default="default", help="Weight initialization method")

    # Visualization / preprocessing
    parser.add_argument("--vis-plot", action="store_true", help="Enable TSNE visualization")
    parser.add_argument("--fill_method", type=str, default="mean", help="Fill method: mean, zero, nearest")

    # Loss weights
    parser.add_argument(
        "--lambda_1",
        type=float,
        default=1.0,
        help="Reserved option fixed at 1; use --lambda-align for global alignment.",
    )
    parser.add_argument(
        "--lambda-align",
        "--lambda_align",
        "--lambda-gram",
        "--lambda_gram",
        dest="lambda_align",
        type=float,
        default=1.0,
        help="Global alignment weight in L_Align.",
    )
    parser.add_argument(
        "--lambda-da",
        "--lambda_da",
        dest="lambda_da",
        type=float,
        default=1.0,
        help="Reserved option fixed at 1; augmentation weight is 1.",
    )
    parser.add_argument(
        "--lambda_1d_cross",
        type=float,
        default=1.0,
        help="Weight for reconstructing the 1D latent from the 2D and 3D latents.",
    )
    parser.add_argument(
        "--lambda_2d_cross",
        type=float,
        default=0.0,
        help="Reserved option fixed at 0; 2D reconstruction is monitoring-only.",
    )
    parser.add_argument(
        "--lambda_3d_cross",
        type=float,
        default=1.0,
        help="Weight for reconstructing the 3D latent from the 1D and 2D latents.",
    )
    parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--task_dropout", type=float, default=0.8)

    # Downstream decoder input
    raw_1d_group = parser.add_mutually_exclusive_group()
    raw_1d_group.add_argument(
        "--use-raw-1d",
        dest="use_raw_1d",
        action="store_true",
        help="Include the original raw 1D molecular features in the downstream decoder input.",
    )
    raw_1d_group.add_argument(
        "--no-raw-1d",
        dest="use_raw_1d",
        action="store_false",
        help="Exclude the original raw 1D molecular features from the downstream decoder input.",
    )
    # Include raw 1D features by default.
    parser.set_defaults(use_raw_1d=True)

    parser.add_argument(
        "--note",
        type=str,
        default="",
        help="Optional note to append to model name."
    )
    parser.add_argument("--timestamp", type=str, default="", help="Timestamp to locate unique checkpoint.")

    args = parser.parse_args()

    # Validate fixed loss coefficients.
    if args.lambda_1 != 1.0:
        parser.error("--lambda_1 is fixed at 1; use --lambda-align for lambda_Align.")
    if args.lambda_da != 1.0:
        parser.error("--lambda-da is fixed at 1 because L_Aug has unit weight.")
    if args.lambda_2d_cross != 0.0:
        parser.error("--lambda_2d_cross is fixed at 0; L_Rec contains only 1D/3D paths.")

    args.n_steps = 1

    return args


if __name__ == "__main__":
    # Print command-line arguments.
    a = get_args()
    print(a)
