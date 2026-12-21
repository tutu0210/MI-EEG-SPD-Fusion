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
    if dataset_name in ["AlexMI", "AlexMI2"]:
        return AlexMI_chn_names
    if dataset_name == "3ClassMI":
        return Your3ClassMI_chn_names

    raise ValueError(f"Unknown dataset_name={dataset_name}")


def process_and_replace_loader(loader, dataset_name):
    """
    Target adaptation:
        train split EA uses only 30% train trials
        test split EA uses only 70% test trials

    This matches the no-leakage setting.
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


# def load_source_checkpoint_for_target(model, ckpt_path, device):
#     """
#     Load source-trained feature extractor into target model.
#
#     Source classifier:
#         512 -> 3
#
#     Target classifier:
#         512 -> 2
#
#     Therefore classifier parameters must be skipped.
#     Shape-mismatched parameters are also skipped automatically.
#     """
#     if ckpt_path is None or ckpt_path == "":
#         print("No source checkpoint provided. Target model uses MIRepNet pretrain only.")
#         return
#
#     if not os.path.exists(ckpt_path):
#         raise FileNotFoundError(f"Cannot find source checkpoint: {ckpt_path}")
#
#     print("Loading source checkpoint:", ckpt_path)
#
#     ckpt = torch.load(ckpt_path, map_location=device)
#     source_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
#
#     target_state = model.state_dict()
#
#     load_state = {}
#     skipped = []
#
#     for k, v in source_state.items():
#         # Top-level classifier must be target-specific.
#         if k.startswith("classifier."):
#             skipped.append(k)
#             continue
#
#         if k in target_state and target_state[k].shape == v.shape:
#             load_state[k] = v
#         else:
#             skipped.append(k)
#
#     model.load_state_dict(load_state, strict=False)
#
#     print(f"Loaded {len(load_state)} parameters from source checkpoint")
#     print(f"Skipped {len(skipped)} parameters")
#     if len(skipped) > 0:
#         print("Skipped keys example:", skipped[:10])
def load_source_checkpoint_for_target(
    model,
    ckpt_path,
    device,
    load_backbone=False,
    load_fusion_norm=True,
):
    """
    Load source-trained parameters into target model.

    Recommended setting:
        load_backbone=False

    Reason:
        Source full fine-tuning on 3ClassMI may damage the original MIRepNet
        representation for AlexMI2. Therefore, by default we only load:
            riem_branch.*
            fusion_norm.*

        We always skip:
            classifier.*
    """
    if ckpt_path is None or ckpt_path == "":
        print("No source checkpoint provided. Target model uses MIRepNet pretrain only.")
        return

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Cannot find source checkpoint: {ckpt_path}")

    print("Loading source checkpoint:", ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device)
    source_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    target_state = model.state_dict()

    load_state = {}
    skipped = []

    for k, v in source_state.items():

        # 1. Source classifier is 512->3, target classifier is 512->2.
        # Always skip it.
        if k.startswith("classifier."):
            skipped.append(k)
            continue

        # 2. By default, do not load source-trained MIRepNet backbone.
        # Keep original MIRepNet pretraining for AlexMI2.
        if (not load_backbone) and k.startswith("backbone."):
            skipped.append(k)
            continue

        # 3. Optional: skip fusion norm.
        if (not load_fusion_norm) and k.startswith("fusion_norm."):
            skipped.append(k)
            continue

        if k in target_state and target_state[k].shape == v.shape:
            load_state[k] = v
        else:
            skipped.append(k)

    model.load_state_dict(load_state, strict=False)

    print(f"Loaded {len(load_state)} parameters from source checkpoint")
    print(f"Skipped {len(skipped)} parameters")

    loaded_prefix = sorted(set([k.split(".")[0] for k in load_state.keys()]))
    skipped_prefix = sorted(set([k.split(".")[0] for k in skipped]))

    print("Loaded module prefixes:", loaded_prefix)
    print("Skipped module prefixes:", skipped_prefix)

    if len(skipped) > 0:
        print("Skipped keys example:", skipped[:10])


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


def run_experiment(args, log_file):
    print("Using target utils file:", __file__)

    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    os.makedirs("./result/log", exist_ok=True)
    os.makedirs("./result/acc", exist_ok=True)

    log_filename = f"./result/log/{args.dataset_name}_{args.model_name}_{now}_log.txt"
    csv_filename = f"./result/acc/{args.dataset_name}_{args.model_name}_{now}_results.csv"

    file_handler = open(log_filename, "w")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_subjects = {
        "AlexMI": 8,
        "AlexMI2": 8,
    }

    args.sub_num = dataset_subjects.get(args.dataset_name, 0)

    print("dataset_name:", args.dataset_name, "sub_num:", args.sub_num)
    print("device:", device)

    if args.sub_num == 0:
        raise ValueError(
            f"Unknown dataset_name={args.dataset_name}. "
            "Use AlexMI or AlexMI2."
        )

    results = []

    for seed_offset in range(args.num_exp):
        seed = seed_offset + 666
        set_seed(seed)

        subject_results = {}

        for subject in range(args.sub_num):
            msg = f"Starting Subject {subject}: Seed {seed}\n"
            print(msg.strip())

            log_file.write(msg)
            file_handler.write(msg)

            val_acc = train_subject(
                args=args,
                subject=subject,
                seed=seed,
                device=device,
                log_file=log_file,
                file_handler=file_handler,
            )

            subject_results[subject] = val_acc

        results.append([seed] + list(subject_results.values()))

    save_results(results, args.sub_num, csv_filename)

    file_handler.close()


def train_subject(args, subject, seed, device, log_file, file_handler=None):
    args.sub = [subject]

    dataset = EEGTransferDataset(args=args)

    inferred_riem_dim = dataset.riem.shape[1]
    if args.riem_dim != inferred_riem_dim:
        print(
            f"Warning: args.riem_dim={args.riem_dim}, "
            f"inferred={inferred_riem_dim}. Using inferred value."
        )
        args.riem_dim = inferred_riem_dim

    indices = np.arange(len(dataset))

    stratify_labels = dataset.y if getattr(args, "stratify_split", False) else None

    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_split,
        random_state=seed,
        stratify=stratify_labels,
    )

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    print(
        f"Seed: {seed}, Subject: {subject}, "
        f"train={len(train_dataset)}, test={len(val_dataset)}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    train_loader = process_and_replace_loader(
        train_loader,
        dataset_name=args.dataset_name,
    )

    val_loader = process_and_replace_loader(
        val_loader,
        dataset_name=args.dataset_name,
    )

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

    # load_source_checkpoint_for_target(
    #     model=model,
    #     ckpt_path=args.source_ckpt,
    #     device=device,
    # )

    load_source_checkpoint_for_target(
        model=model,
        ckpt_path=args.source_ckpt,
        device=device,
        load_backbone=getattr(args, "load_source_backbone", False),
        load_fusion_norm=not getattr(args, "no_load_source_fusion_norm", False),
    )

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

    final_val_acc = 0.0

    for epoch in range(args.epochs):
        train_loss, train_acc, lr = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
        )

        val_loss, val_acc = evaluate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        final_val_acc = val_acc

        msg = (
            f"Seed: {seed}, Subject: {subject}, Epoch: {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
            f"LR: {lr:.6f}\n"
        )

        print(msg.strip())
        log_file.write(msg)

        if file_handler is not None:
            file_handler.write(msg)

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
