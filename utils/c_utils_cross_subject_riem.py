import os
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from torch.utils.data import DataLoader, TensorDataset

from utils.channel_list import *
from dataset_cross_subject_riem import CrossSubjectRiemDataset
from model.mlm_riem_cross_subject import MIRepNetRiemCrossSubjectConcat


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def EA(x):
    """
    x: [N, C, T]
    """
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))

    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])

    refEA = np.mean(cov, axis=0)

    # 数值稳定
    refEA = refEA + 1e-6 * np.eye(refEA.shape[0])

    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    sqrtRefEA = np.real(sqrtRefEA)

    XEA = np.zeros_like(x, dtype=np.float32)

    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])

    return XEA.astype(np.float32)


def pad_missing_channels_diff(x, target_channels, actual_channels):
    """
    x: [B, C, T]
    return: [B, 45, T]
    """
    B, C, T = x.shape
    num_target = len(target_channels)

    existing_pos = np.array([channel_positions[ch] for ch in actual_channels])
    target_pos = np.array([channel_positions[ch] for ch in target_channels])

    W = np.zeros((num_target, C))

    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            dist = cdist([pos], existing_pos)[0]
            weights = 1.0 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights

    padded = np.zeros((B, num_target, T), dtype=np.float32)

    for b in range(B):
        padded[b] = W @ x[b]

    return padded


def get_channel_names(dataset_name):
    if dataset_name == "3ClassMI":
        return Your3ClassMI_chn_names

    raise ValueError(f"Unknown dataset_name: {dataset_name}")


def process_dataset_to_loader(
    dataset,
    dataset_name,
    batch_size,
    shuffle,
    num_workers=0,
):
    """
    核心预处理：

    EEG branch:
        原始 EEG
        -> 按 subject 分开 EA
        -> 45 通道模板映射
        -> DataLoader

    Riem branch:
        riem_features_original.npy
        -> 直接进入 Riem MLP
    """

    X = dataset.X.astype(np.float32)
    riem = dataset.riem.astype(np.float32)
    y = dataset.y.astype(np.int64)
    subjects = dataset.subjects

    print("[Process] before EA X:", X.shape)
    print("[Process] riem:", riem.shape)
    print("[Process] labels:", y.shape)

    X_ea = np.zeros_like(X, dtype=np.float32)

    # 关键：source 里 24 个 subject 不混在一起算 EA
    for sub in np.unique(subjects):
        idx = np.where(subjects == sub)[0]
        X_ea[idx] = EA(X[idx])
        print(f"[Process] EA subject={sub}, trials={len(idx)}")

    actual_channels = get_channel_names(dataset_name)

    X_45 = pad_missing_channels_diff(
        X_ea,
        use_channels_names,
        actual_channels,
    ).astype(np.float32)

    print("[Process] after EA + 45 mapping X:", X_45.shape)
    print("[Process] riem final:", riem.shape)

    tensor_dataset = TensorDataset(
        torch.tensor(X_45, dtype=torch.float32),
        torch.tensor(riem, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )

    loader = DataLoader(
        tensor_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )

    return loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total = 0
    correct = 0

    for data, riem_feat, labels in loader:
        data = data.to(device).float()
        riem_feat = riem_feat.to(device).float()
        labels = labels.to(device).long()

        _, logits = model(data, riem_feat)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = torch.argmax(logits, dim=1)

        total += labels.size(0)
        correct += (pred == labels).sum().item()

    avg_loss = total_loss / max(len(loader), 1)
    acc = correct / max(total, 1) * 100.0

    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for data, riem_feat, labels in loader:
            data = data.to(device).float()
            riem_feat = riem_feat.to(device).float()
            labels = labels.to(device).long()

            _, logits = model(data, riem_feat)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            pred = torch.argmax(logits, dim=1)

            total += labels.size(0)
            correct += (pred == labels).sum().item()

    avg_loss = total_loss / max(len(loader), 1)
    acc = correct / max(total, 1) * 100.0

    return avg_loss, acc


def train_test_one_target(args, target_subject, seed, device):
    """
    LOSO:
        train subjects = 除 target_subject 外的 24 人
        test subject = target_subject
    """

    print("\n" + "=" * 100)
    print(f"[LOSO] seed={seed}, target_subject={target_subject}")
    print("=" * 100)

    train_dataset = CrossSubjectRiemDataset(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        riem_name=args.riem_name,
        mode="source_except_target",
        target_subject=target_subject,
    )

    test_dataset = CrossSubjectRiemDataset(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        riem_name=args.riem_name,
        mode="target_subject",
        target_subject=target_subject,
    )

    if train_dataset.riem_dim != args.riem_dim:
        raise ValueError(
            f"args.riem_dim={args.riem_dim}, but file riem_dim={train_dataset.riem_dim}"
        )

    train_loader = process_dataset_to_loader(
        train_dataset,
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    test_loader = process_dataset_to_loader(
        test_dataset,
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = MIRepNetRiemCrossSubjectConcat(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        riem_dim=args.riem_dim,
        pretrain=args.pretrain_path,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        scheduler.step()
        curr_lr = optimizer.param_groups[0]["lr"]

        print(
            f"[Train] seed={seed}, target={target_subject}, "
            f"epoch={epoch + 1}/{args.epochs}, "
            f"loss={train_loss:.4f}, acc={train_acc:.2f}%, lr={curr_lr:.6f}"
        )

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    print(
        f"[Test] seed={seed}, target_subject={target_subject}, "
        f"test_loss={test_loss:.4f}, test_acc={test_acc:.2f}%"
    )

    return test_acc


def save_results(results, subject_ids, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    columns = ["Seed"] + [f"Subject_{sub}_Acc" for sub in subject_ids]
    df = pd.DataFrame(results, columns=columns)

    df["Seed_Avg_Acc"] = df.iloc[:, 1:].mean(axis=1)

    avg_row = ["Average"]
    for col in columns[1:]:
        avg_row.append(df[col].mean())
    avg_row.append(df["Seed_Avg_Acc"].mean())

    df.loc[len(df)] = avg_row

    df.to_csv(filename, index=False)
    print(f"[Result] saved to {filename}")
    print(df)

    return df


def run_cross_subject_experiment(args):
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    os.makedirs("./result/acc", exist_ok=True)
    os.makedirs("./result/log", exist_ok=True)

    csv_filename = (
        f"./result/acc/"
        f"{args.dataset_name}_{args.model_name}_{now}_results.csv"
    )

    subjects_path = os.path.join(args.data_dir, "subjects.npy")

    if not os.path.exists(subjects_path):
        raise FileNotFoundError(subjects_path)

    subject_ids = np.unique(np.load(subjects_path))
    subject_ids = np.sort(subject_ids)

    print("[Run] subjects:", subject_ids)
    print("[Run] total subjects:", len(subject_ids))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[Run] device:", device)

    all_seed_results = []

    for exp_id in range(args.num_exp):
        seed = 666 + exp_id
        set_seed(seed)

        print("\n" + "#" * 100)
        print(f"[Seed] {seed}")
        print("#" * 100)

        seed_result = [seed]

        for target_subject in subject_ids:
            acc = train_test_one_target(
                args=args,
                target_subject=target_subject,
                seed=seed,
                device=device,
            )

            seed_result.append(acc)

        all_seed_results.append(seed_result)

        # 每个 seed 完成后先保存一次，防止中途断掉
        save_results(all_seed_results, subject_ids, csv_filename)

    save_results(all_seed_results, subject_ids, csv_filename)
