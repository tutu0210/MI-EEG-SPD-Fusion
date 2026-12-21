from datetime import datetime
import argparse

from utils.c_utils_alexmi2_riem_only import *


def parse_args():
    parser = argparse.ArgumentParser(
        description="AlexMI2 Riemannian-only classification"
    )

    parser.add_argument("--dataset_name", default="AlexMI2", help="EEG dataset name")
    parser.add_argument("--model_name", default="RiemOnly", help="Model identifier")

    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay")

    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)

    parser.add_argument("--scheduler", choices=["cosine", "step", "none"], default="cosine")
    parser.add_argument("--step_size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)

    # AlexMI2 是 16 通道，黎曼上三角特征维度 16*17/2=136
    parser.add_argument("--riem_dim", type=int, default=136)
    parser.add_argument("--num_classes", type=int, default=2)

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split", type=float, default=0.7)

    parser.add_argument("--num_exp", type=int, default=1)

    return parser.parse_args()


if __name__ == "__main__":
    print("Starting AlexMI2 Riemannian-only Classification\n")

    args = parse_args()

    args.datasetchnname = []
    args.sub_num = 0

    experiment_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    log_file = open(
        f"./result3/log/{args.dataset_name}_{args.model_name}_{experiment_time}_log.txt",
        "w"
    )

    try:
        run_experiment(args, log_file)
    finally:
        log_file.close()

    print("Experiment completed successfully")
