import os
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# 用你双分支已经跑通的 dataset 文件
# 如果你的文件名不是 dataset_alexmi2_riem.py，就改成你现在双分支里正在 import 的那个 dataset 文件
from dataset_alexmi2_riem import EEGDataset

from model.alexmi2_riem_only import RiemannianOnlyNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_to_riem_dataset(split_data):
    """
    split_data 中每个 sample 应该是:
        data, riem_feat, label

    这里 data 不用，只保留 riem_feat 和 label。
    不做 z-score，不做任何标准化。
    """
    all_riem = []
    all_labels = []

    for i in range(len(split_data)):
        data, riem_feat, label = split_data[i]

        if isinstance(riem_feat, torch.Tensor):
            riem_feat = riem_feat.detach().cpu().numpy()

        if isinstance(label, torch.Tensor):
            label = label.detach().cpu()

        all_riem.append(riem_feat)
        all_labels.append(label)

    riem_np = np.stack(all_riem, axis=0).astype(np.float32)
    labels_tensor = torch.stack(all_labels).long()

    # dummy_data 只是为了兼容 model(data, riem_feat)
    # 真正训练时不会用 data
    dummy_data = torch.zeros((riem_np.shape[0], 1), dtype=torch.float32)

    dataset = TensorDataset(
        dummy_data,
        torch.from_numpy(riem_np).float(),
        labels_tensor
    )

    return dataset


def train(model, train_loader, criterion, optimizer, device, scheduler):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for data, riem_feat, labels in train_loader:
        data = data.to(device).float()
        riem_feat = riem_feat.to(device).float()
        labels = labels.to(device).long()

        _, outputs = model(data, riem_feat)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    if scheduler is not None:
        scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]
    epoch_loss = running_loss / len(train_loader)
    accuracy = correct / total * 100

    return epoch_loss, accuracy, current_lr


def validate(model, val_loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, riem_feat, labels in val_loader:
            data = data.to(device).float()
            riem_feat = riem_feat.to(device).float()
            labels = labels.to(device).long()

            _, outputs = model(data, riem_feat)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(val_loader)
    accuracy = correct / total * 100

    return epoch_loss, accuracy


def run_experiment(args, log_file):
    print("Using utils file:", __file__)

    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"./result/log/{args.dataset_name}_{args.model_name}_{now}_log.txt"
    csv_filename = f"./result/acc/{args.dataset_name}_{args.model_name}_{now}_results.csv"

    os.makedirs(os.path.dirname(log_filename), exist_ok=True)
    os.makedirs(os.path.dirname(csv_filename), exist_ok=True)

    file_handler = open(log_filename, "w")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("dataset_name:", args.dataset_name)
    print("device:", device)

    results = []

    dataset_subjects = {
        "AlexMI": 8,
        "AlexMI2": 8,
        "3ClassMI": 25,
        "BNCI2014001": 9,
        "BNCI2015001": 12,
        "BNCI2014004": 9,
        "BNCI2014001-4": 9,
    }

    args.sub_num = dataset_subjects.get(args.dataset_name, 0)

    print("sub_num:", args.sub_num)

    if args.sub_num == 0:
        raise ValueError(f"Unknown dataset_name: {args.dataset_name}")

    for seed_offset in range(args.num_exp):
        seed = seed_offset + 666
        set_seed(seed)

        subject_results = {}

        for subject in range(args.sub_num):
            log_message = f"Starting Subject {subject}: Seed {seed}\n"
            print(log_message.strip())

            log_file.write(log_message)
            file_handler.write(log_message)

            val_acc = train_subject(args, subject, seed, device, log_file, file_handler)
            subject_results[subject] = val_acc

        results.append([seed] + list(subject_results.values()))

    save_results(results, args.sub_num, csv_filename)

    file_handler.close()


def train_subject(args, subject, seed, device, log_file, file_handler):
    args.sub = [subject]

    dataset = EEGDataset(args=args)

    train_data, val_data = train_test_split(
        dataset,
        test_size=args.val_split,
        random_state=seed
    )

    train_dataset = split_to_riem_dataset(train_data)
    val_dataset = split_to_riem_dataset(val_data)

    print(
        f"Seed: {seed}, Subject: {subject}, "
        f"train={len(train_dataset)}, test={len(val_dataset)}"
    )

    train_labels = torch.tensor([train_dataset[i][2].item() for i in range(len(train_dataset))])
    val_labels = torch.tensor([val_dataset[i][2].item() for i in range(len(val_dataset))])

    print("train label counts:", torch.bincount(train_labels))
    print("test label counts:", torch.bincount(val_labels))
    print("train riem shape:", train_dataset.tensors[1].shape)
    print("test riem shape:", val_dataset.tensors[1].shape)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    model = RiemannianOnlyNet(
        riem_dim=args.riem_dim,
        n_classes=args.num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    if args.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs
        )
    elif args.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma
        )
    else:
        scheduler = None

    final_val_acc = 0.0

    for epoch in range(args.epochs):
        train_loss, train_acc, curr_lr = train(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scheduler
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
            device
        )

        final_val_acc = val_acc

        message = (
            f"Seed: {seed}, Subject: {subject}, Epoch: {epoch + 1}\n"
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
            f"LR: {curr_lr:.6f}\n"
        )

        print(message.strip())
        log_file.write(message)
        file_handler.write(message)

    return final_val_acc


def save_results(results, subject_count, filename):
    columns = ["Seed"] + [f"Subject_{i}_Acc" for i in range(subject_count)]
    results_df = pd.DataFrame(results, columns=columns)

    results_df["Seed_Avg_Acc"] = results_df.iloc[:, 1:].mean(axis=1)

    subject_avg = results_df.iloc[:, 1:-1].mean(axis=0)
    seed_avg = results_df["Seed_Avg_Acc"].mean()

    summary_row = ["Average"] + subject_avg.tolist() + [seed_avg]
    results_df.loc[len(results_df)] = summary_row

    results_df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")
