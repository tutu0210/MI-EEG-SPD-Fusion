import argparse
import os

from utils.c_utils_cross_subject_riem_37 import run_cross_subject_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cross-subject MIRepNet + Original-channel Riemannian Feature Fusion"
    )

    parser.add_argument("--dataset_name", type=str, default="3ClassMI")
    parser.add_argument("--data_dir", type=str, default="./data/3ClassMI")
    parser.add_argument("--model_name", type=str, default="CrossSubject_RiemOriginal_Concat")

    parser.add_argument("--num_classes", type=int, default=3)

    # 3ClassMI: 20 * 21 / 2 = 210
    parser.add_argument("--riem_dim", type=int, default=210)
    parser.add_argument("--riem_name", type=str, default="riem_features_original.npy")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-6)

    # Target subject few-shot fine-tuning
    parser.add_argument("--val_split", type=float, default=0.7,
                        help="Target subject test split ratio. 0.7 means 30% fine-tune, 70% test.")

    parser.add_argument("--ft_epochs", type=int, default=10,
                        help="Fine-tuning epochs on 30% target trials.")

    parser.add_argument("--ft_lr", type=float, default=1e-4,
                        help="Learning rate for target subject fine-tuning.")

    parser.add_argument("--ft_backbone_lr", type=float, default=3e-5,
                        help="Fine-tuning LR for MIRepNet backbone.")

    parser.add_argument("--ft_head_lr", type=float, default=3e-4,
                        help="Fine-tuning LR for Riem branch and fusion head.")

    parser.add_argument("--emb_size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--num_exp", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--pretrain_path", type=str, default="./weight/MIRepNet.pth")
    parser.add_argument("--freeze_backbone", action="store_true")

    args = parser.parse_args()

    os.makedirs("./result/acc", exist_ok=True)
    os.makedirs("./result/log", exist_ok=True)

    print("=" * 100)
    print("[Args]")
    for k, v in vars(args).items():
        print(f"{k}: {v}")
    print("=" * 100)

    return args


if __name__ == "__main__":
    args = parse_args()
    run_cross_subject_experiment(args)
