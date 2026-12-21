import argparse
import os

from utils.c_utils_cross_subject_riem_CORALv1 import run_cross_subject_experiment


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cross-subject MIRepNet + Original-channel Riemannian Feature Fusion + CORAL v1"
    )

    parser.add_argument("--dataset_name", type=str, default="3ClassMI")
    parser.add_argument("--data_dir", type=str, default="./data/3ClassMI")
    parser.add_argument("--model_name", type=str, default="CrossSubject_RiemOriginal_Concat_CORALv1")

    parser.add_argument("--num_classes", type=int, default=3)

    # 3ClassMI: 20 * 21 / 2 = 210
    parser.add_argument("--riem_dim", type=int, default=210)
    parser.add_argument("--riem_name", type=str, default="riem_features_original.npy")

    parser.add_argument("--batch_size", type=int, default=32)

    # Stage 1: source subjects warm-up
    parser.add_argument("--epochs", type=int, default=10, help="Stage 1 source warm-up epochs.")
    parser.add_argument("--lr", type=float, default=0.001, help="兼容旧参数；推荐使用 source_head_lr/source_backbone_lr。")
    parser.add_argument("--source_backbone_lr", type=float, default=1e-4)
    parser.add_argument("--source_head_lr", type=float, default=1e-3)

    # Stage 2: source-target joint adaptation
    parser.add_argument("--adapt_epochs", type=int, default=20)
    parser.add_argument("--adapt_backbone_lr", type=float, default=1e-5)
    parser.add_argument("--adapt_head_lr", type=float, default=3e-4)
    parser.add_argument(
        "--adapt_steps_per_epoch",
        type=int,
        default=0,
        help="0 表示每个 adapt epoch 只遍历一遍 target_train_loader；>0 表示固定 joint update 步数。",
    )

    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.7)
    parser.add_argument("--stratify_split", type=str2bool, default=True)

    # First-version loss weights
    parser.add_argument("--beta_target", type=float, default=1.0)
    parser.add_argument("--lambda_deep", type=float, default=0.00)
    parser.add_argument("--lambda_riem", type=float, default=0.00)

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
