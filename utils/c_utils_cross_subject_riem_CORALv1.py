import os
import random
from datetime import datetime
from itertools import cycle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from utils.channel_list import *
from dataset_cross_subject_riem import CrossSubjectRiemDataset
from model.mlm_riem_cross_subject_CORALv1 import MIRepNetRiemCrossSubjectConcat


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
    注意：调用者负责只传入当前训练 split / 测试 split，避免 EA 泄漏。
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


def process_arrays_to_loader(
    X,
    riem,
    y,
    subjects,
    dataset_name,
    batch_size,
    shuffle,
    num_workers=0,
    desc="",
):
    """
    将 numpy arrays 预处理成 DataLoader。

    EEG branch:
        原始 EEG -> 按当前传入 subjects 分组 EA -> 45 通道模板映射

    Riem branch:
        riem_features_original.npy -> 直接进入 Riem MLP

    注意：
        target_train 和 target_test 会分别调用本函数，所以 EA 不会跨 train/test 泄漏。
    """

    X = X.astype(np.float32)
    riem = riem.astype(np.float32)
    y = y.astype(np.int64)
    subjects = np.asarray(subjects)

    print(f"[Process {desc}] before EA X:", X.shape)
    print(f"[Process {desc}] riem:", riem.shape)
    print(f"[Process {desc}] labels:", y.shape)
    print(f"[Process {desc}] subjects:", np.unique(subjects))

    X_ea = np.zeros_like(X, dtype=np.float32)

    # source 阶段：24 个 subject 分开算 EA
    # target 阶段：target train/test 已经被分开传进来，所以不会泄漏
    for sub in np.unique(subjects):
        idx = np.where(subjects == sub)[0]
        X_ea[idx] = EA(X[idx])
        print(f"[Process {desc}] EA subject={sub}, trials={len(idx)}")

    actual_channels = get_channel_names(dataset_name)

    X_45 = pad_missing_channels_diff(
        X_ea,
        use_channels_names,
        actual_channels,
    ).astype(np.float32)

    print(f"[Process {desc}] after EA + 45 mapping X:", X_45.shape)
    print(f"[Process {desc}] riem final:", riem.shape)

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


def process_dataset_to_loader(
    dataset,
    dataset_name,
    batch_size,
    shuffle,
    num_workers=0,
    desc="",
):
    return process_arrays_to_loader(
        X=dataset.X,
        riem=dataset.riem,
        y=dataset.y,
        subjects=dataset.subjects,
        dataset_name=dataset_name,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        desc=desc,
    )


def coral_loss(source, target):
    """
    CORAL covariance alignment.
    source: [B, D]
    target: [B, D]
    """
    if source.size(0) <= 1 or target.size(0) <= 1:
        return torch.tensor(0.0, device=source.device)

    d = source.size(1)

    source_centered = source - source.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)

    cov_s = source_centered.t().mm(source_centered) / (source.size(0) - 1)
    cov_t = target_centered.t().mm(target_centered) / (target.size(0) - 1)

    return F.mse_loss(cov_s, cov_t) / (4.0 * d * d)


def coral_mean_loss(source, target, mean_weight=1.0):
    """
    第一版使用 mean + covariance alignment。
    """
    loss_cov = coral_loss(source, target)
    loss_mean = F.mse_loss(source.mean(dim=0), target.mean(dim=0))
    return loss_cov + mean_weight * loss_mean


def make_group_optimizer(model, backbone_lr, head_lr, weight_decay):
    """
    backbone 小学习率，Riem branch + fusion head 大学习率。
    """
    return optim.Adam(
        [
            {
                "params": filter(lambda p: p.requires_grad, model.backbone.parameters()),
                "lr": backbone_lr,
            },
            {
                "params": filter(lambda p: p.requires_grad, model.riem_branch.parameters()),
                "lr": head_lr,
            },
            {
                "params": filter(lambda p: p.requires_grad, model.fusion_head.parameters()),
                "lr": head_lr,
            },
        ],
        weight_decay=weight_decay,
    )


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


def train_joint_adapt_one_epoch(
    model,
    source_loader,
    target_loader,
    criterion,
    optimizer,
    device,
    beta_target=0.5,
    lambda_deep=0.05,
    lambda_riem=0.05,
    adapt_steps_per_epoch=0,
):
    """
    第一版 joint adaptation:
        L = CE(source)
          + beta * CE(target_train)
          + lambda_deep * CORAL(h_s_deep, h_t_deep)
          + lambda_riem * CORAL(h_s_riem, h_t_riem)

    target_train 的 label 参与 CE；
    target_test 完全不参与训练，也不参与 CORAL。
    """
    model.train()

    if adapt_steps_per_epoch and adapt_steps_per_epoch > 0:
        steps = adapt_steps_per_epoch
        source_iter = cycle(source_loader)
        target_iter = cycle(target_loader)
    else:
        # 默认每个 epoch 遍历一遍 target_train_loader，避免 target 小样本被过度重复采样
        steps = len(target_loader)
        source_iter = cycle(source_loader)
        target_iter = iter(target_loader)

    total_loss_sum = 0.0
    source_cls_sum = 0.0
    target_cls_sum = 0.0
    coral_deep_sum = 0.0
    coral_riem_sum = 0.0

    source_total = 0
    source_correct = 0
    target_total = 0
    target_correct = 0

    for _ in range(steps):
        xs, rs, ys = next(source_iter)
        xt, rt, yt = next(target_iter)

        xs = xs.to(device).float()
        rs = rs.to(device).float()
        ys = ys.to(device).long()

        xt = xt.to(device).float()
        rt = rt.to(device).float()
        yt = yt.to(device).long()

        out_s = model(xs, rs, return_features=True)
        out_t = model(xt, rt, return_features=True)

        loss_source_cls = criterion(out_s["logits"], ys)
        loss_target_cls = criterion(out_t["logits"], yt)

        loss_coral_deep = coral_mean_loss(out_s["h_deep"], out_t["h_deep"])
        loss_coral_riem = coral_mean_loss(out_s["h_riem"], out_t["h_riem"])

        loss = (
            loss_source_cls
            + beta_target * loss_target_cls
            + lambda_deep * loss_coral_deep
            + lambda_riem * loss_coral_riem
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        source_cls_sum += loss_source_cls.item()
        target_cls_sum += loss_target_cls.item()
        coral_deep_sum += loss_coral_deep.item()
        coral_riem_sum += loss_coral_riem.item()

        pred_s = torch.argmax(out_s["logits"], dim=1)
        pred_t = torch.argmax(out_t["logits"], dim=1)

        source_total += ys.size(0)
        source_correct += (pred_s == ys).sum().item()

        target_total += yt.size(0)
        target_correct += (pred_t == yt).sum().item()

    metrics = {
        "loss": total_loss_sum / max(steps, 1),
        "source_cls": source_cls_sum / max(steps, 1),
        "target_cls": target_cls_sum / max(steps, 1),
        "coral_deep": coral_deep_sum / max(steps, 1),
        "coral_riem": coral_riem_sum / max(steps, 1),
        "source_acc": source_correct / max(source_total, 1) * 100.0,
        "target_acc": target_correct / max(target_total, 1) * 100.0,
        "steps": steps,
    }
    return metrics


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
    第一版流程：

    Stage 1:
        source subjects = 除 target_subject 外的 24 人
        用 Source CE warm-up

    Stage 2:
        target subject 按 30/70 切分
        source batch + target_train batch 同时进模型
        Source CE + Target CE + CORAL(deep) + CORAL(riem)

    Stage 3:
        target_test 70% 只测试，不参与训练/对齐
    """

    print("\n" + "=" * 100)
    print(f"[LOSO-CORALv1] seed={seed}, target_subject={target_subject}")
    print("=" * 100)

    source_dataset = CrossSubjectRiemDataset(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        riem_name=args.riem_name,
        mode="source_except_target",
        target_subject=target_subject,
    )

    target_dataset = CrossSubjectRiemDataset(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        riem_name=args.riem_name,
        mode="target_subject",
        target_subject=target_subject,
    )

    if source_dataset.riem_dim != args.riem_dim:
        raise ValueError(
            f"args.riem_dim={args.riem_dim}, but file riem_dim={source_dataset.riem_dim}"
        )

    target_indices = np.arange(len(target_dataset.y))
    stratify = target_dataset.y if args.stratify_split else None

    target_train_idx, target_test_idx = train_test_split(
        target_indices,
        test_size=args.val_split,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )

    print(
        f"[Split] target_subject={target_subject}, "
        f"target_train={len(target_train_idx)}, target_test={len(target_test_idx)}, "
        f"val_split={args.val_split}, stratify={args.stratify_split}"
    )
    print(
        "[Split] target_train labels:",
        np.unique(target_dataset.y[target_train_idx], return_counts=True),
    )
    print(
        "[Split] target_test labels:",
        np.unique(target_dataset.y[target_test_idx], return_counts=True),
    )

    source_loader = process_dataset_to_loader(
        source_dataset,
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        desc="source",
    )

    target_train_loader = process_arrays_to_loader(
        X=target_dataset.X[target_train_idx],
        riem=target_dataset.riem[target_train_idx],
        y=target_dataset.y[target_train_idx],
        subjects=target_dataset.subjects[target_train_idx],
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        desc="target_train",
    )

    target_test_loader = process_arrays_to_loader(
        X=target_dataset.X[target_test_idx],
        riem=target_dataset.riem[target_test_idx],
        y=target_dataset.y[target_test_idx],
        subjects=target_dataset.subjects[target_test_idx],
        dataset_name=args.dataset_name,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        desc="target_test",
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

    # -------------------------
    # Stage 1: source warm-up
    # -------------------------
    source_optimizer = make_group_optimizer(
        model,
        backbone_lr=args.source_backbone_lr,
        head_lr=args.source_head_lr,
        weight_decay=args.weight_decay,
    )

    source_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        source_optimizer,
        T_max=max(args.epochs, 1),
    )

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model,
            source_loader,
            criterion,
            source_optimizer,
            device,
        )

        source_scheduler.step()
        curr_backbone_lr = source_optimizer.param_groups[0]["lr"]
        curr_head_lr = source_optimizer.param_groups[1]["lr"]

        print(
            f"[Stage1 Source Warmup] seed={seed}, target={target_subject}, "
            f"epoch={epoch + 1}/{args.epochs}, "
            f"loss={train_loss:.4f}, acc={train_acc:.2f}%, "
            f"backbone_lr={curr_backbone_lr:.8f}, head_lr={curr_head_lr:.8f}"
        )

    zero_loss, zero_acc = evaluate(model, target_test_loader, criterion, device)
    print(
        f"[Zero-shot Before Adapt] seed={seed}, target_subject={target_subject}, "
        f"test_loss={zero_loss:.4f}, test_acc={zero_acc:.2f}%"
    )

    # -----------------------------------------------
    # Stage 2: source-target joint adaptation + CORAL
    # -----------------------------------------------
    adapt_optimizer = make_group_optimizer(
        model,
        backbone_lr=args.adapt_backbone_lr,
        head_lr=args.adapt_head_lr,
        weight_decay=args.weight_decay,
    )

    adapt_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        adapt_optimizer,
        T_max=max(args.adapt_epochs, 1),
    )

    for epoch in range(args.adapt_epochs):
        metrics = train_joint_adapt_one_epoch(
            model=model,
            source_loader=source_loader,
            target_loader=target_train_loader,
            criterion=criterion,
            optimizer=adapt_optimizer,
            device=device,
            beta_target=args.beta_target,
            lambda_deep=args.lambda_deep,
            lambda_riem=args.lambda_riem,
            adapt_steps_per_epoch=args.adapt_steps_per_epoch,
        )

        adapt_scheduler.step()
        curr_backbone_lr = adapt_optimizer.param_groups[0]["lr"]
        curr_head_lr = adapt_optimizer.param_groups[1]["lr"]

        print(
            f"[Stage2 Joint Adapt] seed={seed}, target={target_subject}, "
            f"epoch={epoch + 1}/{args.adapt_epochs}, steps={metrics['steps']}, "
            f"loss={metrics['loss']:.4f}, "
            f"src_cls={metrics['source_cls']:.4f}, tgt_cls={metrics['target_cls']:.4f}, "
            f"coral_deep={metrics['coral_deep']:.6f}, coral_riem={metrics['coral_riem']:.6f}, "
            f"src_acc={metrics['source_acc']:.2f}%, tgt_acc={metrics['target_acc']:.2f}%, "
            f"backbone_lr={curr_backbone_lr:.8f}, head_lr={curr_head_lr:.8f}"
        )

    # -------------------------
    # Stage 3: target test
    # -------------------------
    test_loss, test_acc = evaluate(
        model,
        target_test_loader,
        criterion,
        device,
    )

    print(
        f"[Target Test] seed={seed}, target_subject={target_subject}, "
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
