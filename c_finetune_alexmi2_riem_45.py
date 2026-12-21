from datetime import datetime
import argparse
import os

from utils.c_utils_alexmi2_riem_45 import *


def parse_args():
    parser = argparse.ArgumentParser(
        description="AlexMI binary classification with MIRepNet + Riemannian feature fusion"
    )

    # Experiment configuration
    parser.add_argument("--dataset_name", default="AlexMI2", help="Dataset name: AlexMI or AlexMI2")
    parser.add_argument("--model_name", default="MIRepNet_Riem_AlexMI2", help="Model identifier")

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay")

    # Optimizer selection
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)

    # Scheduler configuration
    parser.add_argument("--scheduler", choices=["cosine", "step", "none"], default="cosine")
    parser.add_argument("--step_size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)

    # Model architecture
    parser.add_argument("--emb_size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num_classes", type=int, default=2)

    # Riemannian branch
    parser.add_argument("--riem_dim", type=int, default=1035, help="AlexMI 16-channel upper-triangle log-cov dim")
    parser.add_argument(
        "--riem_name",
        type=str,
        default="riem_features_45.npy",
        help="Riemannian feature filename under ./data/<dataset_name>/",
    )
    parser.add_argument("--riem_dropout", type=float, default=0.3)
    parser.add_argument("--fusion_dropout", type=float, default=0.5)
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze MIRepNet embedding+transformer")

    # Data loading and split
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split", type=float, default=0.7, help="0.7 means 30% train / 70% test")
    parser.add_argument(
        "--stratify_split",
        action="store_true",
        help="Optional: preserve class ratio in 30/70 split. Off by default to stay closer to original code.",
    )

    # Experiment repetition
    parser.add_argument("--num_exp", type=int, default=1)

    # Pretrained weights
    parser.add_argument("--pretrain_path", default="./weight/MIRepNet.pth")

    return parser.parse_args()


if __name__ == "__main__":
    print("Starting AlexMI MIRepNet + Riemannian Feature Fusion\n")
    args = parse_args()

    args.datasetchnname = []
    args.sub_num = 0

    os.makedirs("./result3/log", exist_ok=True)
    experiment_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = open(
        f"./result3/log/{args.dataset_name}_{args.model_name}_{experiment_time}_log.txt",
        "w",
    )

    try:
        run_experiment(args, log_file)
    finally:
        log_file.close()

    print("Experiment completed successfully")
