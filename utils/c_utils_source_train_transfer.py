import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset, Subset

from dataset_transfer_riem_45 import EEGTransferDataset
from model.mlm_riem_transfer import MIRepNetRiemTransfer
from utils.channel_list import *


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pad_missing_channels_diff(x, target_channels, actual_channels):
    """
    Channel-template interpolation.

    x:
        [B, C_original, T]

    return:
        [B, 45, T]
    """
    B, C, T = x.shape
    num_target = len(target_channels)

    existing_pos = np.array([channel_positions[ch] for ch in actual_channels])
    target_pos = np.array([channel_positions[ch] for ch in target_channels])

    W = np.zeros((num_target, C), dtype=np.float32)

    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            dist = cdist([pos], existing_pos)[0]
            weights = 1.0 / (dist + 1e-6)
            weights = weights / weights.sum()
            W[i] = weights.astype(np.float32)

    padded = np.zeros((B, num_target, T), dtype=np.float32)

    for b in range(B):
        padded[b] = W @ x[b]

    return padded


def EA(x):
    """
    Euclidean Alignment.

    x:
        [N, C, T]
    """
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]), dtype=np.float64)

    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])

    refEA = np.mean(cov, axis=0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)

    XEA = np.zeros(x.shape, dtype=np.float64)

    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])

    return XEA.astype(np.float32)


def get_channel_names(dataset_name):
    if dataset_name == "3ClassMI":
        return Your3ClassMI_chn_names
    if dataset_name in ["AlexMI", "AlexMI2"]:
        return AlexMI_chn_names

    raise ValueError(f"Unknown dataset_name={dataset_name}")


def get_subject_ids_from_loader_dataset(loader_dataset):
    """
    Try to recover subject IDs from Dataset or Subset.
    Used for subject-wise EA in source training.
    """
    if isinstance(loader_dataset, Subset):
        base_dataset = loader_dataset.dataset
        indices = np.asarray(loader_dataset.indices)

        if hasattr(base_dataset, "subjects"):
            return base_dataset.subjects[indices]

    if hasattr(loader_dataset, "subjects"):
        return loader_dataset.subjects

    return None


def apply_ea_by_subject(data_np, subject_ids):
    """
    Apply EA separately for each subject to avoid mixing subject covariance.
    """
    if subject_ids is None:
        print("Warning: subject_ids not found. Applying EA on the whole split.")
        return EA(data_np)

    processed = np.zeros_like(data_np, dtype=np.float32)

    for sub in np.unique(subject_ids):
        mask = subject_ids == sub
        processed[mask] = EA(data_np[mask])

    return processed


def process_and_replace_loader(loader, dataset_name, ea_by_subject=True):
    """
    Collect all samples from a split, apply:
        EEG branch: EA -> 45-channel template mapping
        Riem branch: keep offline riem_features_45.npy

    return:
        DataLoader over TensorDataset(processed_eeg, riem_feat, label)
    """
    all_data = []
    all_riem = []
    all_labels = []

    for i in range(len(loader.dataset)):
        data, riem_feat, label = loader.dataset[i]
        all_data.append(data.numpy())
        all_riem.append(riem_feat.numpy())
        all_labels.append(label)

    data_np = np.stack(all_data, axis=0).astype(np.float32)
    riem_np = np.stack(all_riem, axis=0).astype(np.float32)
    labels_tensor = torch.stack(all_labels).long()

    subject_ids = get_subject_ids_from_loader_dataset(loader.dataset)

    if ea_by_subject:
        processed_data = apply_ea_by_subject(data_np, subject_ids)
    else:
        processed_data = EA(data_np)

    print("before EEG processed:", processed_data.shape)

    channels_names = get_channel_names(dataset_name)

    processed_data = pad_missing_channels_diff(
        processed_data,
        target_channels=use_channels_names,
        actual_channels=channels_names,
    )

    print("after EEG processed:", processed_data.shape)
    print("riem features:", riem_np.shape)
    print("labels:", labels_tensor.shape)

    new_dataset = TensorDataset(
        torch.from_numpy(processed_data).float(),
        torch.from_numpy(riem_np).float(),
        labels_tensor,
    )

    loader_args = {
        "batch_size": loader.batch_size,
        "shuffle": isinstance(loader.sampler, torch.utils.data.RandomSampler),
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "drop_last": loader.drop_last,
    }

    return DataLoader(new_dataset, **loader_args)


def train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler=None):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for data, riem_feat, labels in train_loader:
        data = data.to(device).float()
        riem_feat = riem_feat.to(device).float()
        labels = labels.to(device).long()

        _, logits = model(data, riem_feat)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predicted = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    if scheduler is not None:
        scheduler.step()

    epoch_loss = running_loss / max(len(train_loader), 1)
    acc = correct / max(total, 1) * 100
    lr = optimizer.param_groups[0]["lr"]

    return epoch_loss, acc, lr


def evaluate(model, val_loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, riem_feat, labels in val_loader:
            data = data.to(device).float()
            riem_feat = riem_feat.to(device).float()
            labels = labels.to(device).long()

            _, logits = model(data, riem_feat)
            loss = criterion(logits, labels)

            running_loss += loss.item()

            predicted = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / max(len(val_loader), 1)
    acc = correct / max(total, 1) * 100

    return epoch_loss, acc


def save_source_checkpoint(model, args, save_path, epoch, best_val_acc=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "source_dataset": args.dataset_name,
            "num_classes": args.num_classes,
            "riem_dim": args.riem_dim,
            "emb_size": args.emb_size,
            "depth": args.depth,
        },
        save_path,
    )

    print("Saved source checkpoint to:", save_path)


def run_source_training(args, log_file):
    print("Using source utils file:", __file__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    args.source_all_subjects = True

    set_seed(args.seed)

    dataset = EEGTransferDataset(args=args)

    inferred_riem_dim = dataset.riem.shape[1]
    if args.riem_dim != inferred_riem_dim:
        print(
            f"Warning: args.riem_dim={args.riem_dim}, "
            f"inferred={inferred_riem_dim}. Using inferred value."
        )
        args.riem_dim = inferred_riem_dim

    indices = np.arange(len(dataset))

    if args.source_val_split > 0:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=args.source_val_split,
            random_state=args.seed,
            stratify=dataset.y,
        )
        train_dataset = Subset(dataset, train_idx)
        val_dataset = Subset(dataset, val_idx)
    else:
        train_dataset = dataset
        val_dataset = None

    print("source train samples:", len(train_dataset))
    if val_dataset is not None:
        print("source val samples:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    train_loader = process_and_replace_loader(
        train_loader,
        dataset_name=args.dataset_name,
        ea_by_subject=True,
    )

    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        val_loader = process_and_replace_loader(
            val_loader,
            dataset_name=args.dataset_name,
            ea_by_subject=True,
        )
    else:
        val_loader = None

    model = MIRepNetRiemTransfer(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        riem_dim=args.riem_dim,
        pretrain=args.pretrain_path,
        freeze_backbone=args.freeze_backbone,
        riem_dropout=args.riem_dropout,
        fusion_dropout=args.fusion_dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    if args.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )
    elif args.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma,
        )
    elif args.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")

    best_val_acc = -1.0

    for epoch in range(args.epochs):
        train_loss, train_acc, lr = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
        )

        if val_loader is not None:
            val_loss, val_acc = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
            )

            msg = (
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
                f"LR: {lr:.6f}\n"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_source_checkpoint(
                    model=model,
                    args=args,
                    save_path=args.save_path,
                    epoch=epoch + 1,
                    best_val_acc=best_val_acc,
                )

        else:
            msg = (
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                f"LR: {lr:.6f}\n"
            )

            save_source_checkpoint(
                model=model,
                args=args,
                save_path=args.save_path,
                epoch=epoch + 1,
                best_val_acc=None,
            )

        print(msg.strip())
        log_file.write(msg)

    print("Source training finished.")
    print("Best source val acc:", best_val_acc if val_loader is not None else "N/A")
