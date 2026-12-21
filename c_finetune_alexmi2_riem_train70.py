"""AlexMI2 original dual branch, 70% training and 30% test.
New standalone entry; preserves original model and preprocessing.
Fixes 1-based subject selection and singleton BN tails. Existing files are read-only.
"""
import sys
import os
import argparse
from pathlib import Path
sys.dont_write_bytecode=True
bootstrap_parser=argparse.ArgumentParser(add_help=False)
bootstrap_parser.add_argument('--project_dir',default=str(Path(__file__).resolve().parent))
bootstrap_args,_=bootstrap_parser.parse_known_args()
PROJECT_ROOT=Path(bootstrap_args.project_dir).resolve()
if not (PROJECT_ROOT/'model/mlm_riem_alexmi2.py').is_file():
    raise FileNotFoundError('Copy this script into the project root or supply --project_dir')
sys.path.insert(0,str(PROJECT_ROOT))

def singleton_bn_pre(module, inputs):
    module._tail_restore=module.training and inputs[0].shape[0]==1
    if module._tail_restore:module.training=False

def singleton_bn_post(module, inputs, output):
    if getattr(module,'_tail_restore',False):module.training=True

import numpy as np
import torch
from sklearn import preprocessing
from torch.utils.data import Dataset


class EEGDataset(Dataset):
    """
    AlexMI binary downstream dataset with offline Riemannian features.

    Expected files:
        ./data/AlexMI/X.npy
        ./data/AlexMI/labels.npy
        ./data/AlexMI/subjects.npy
        ./data/AlexMI/riem_features.npy

    Expected shapes:
        X.npy              [N, 16, T], e.g. [320, 16, 751]
        labels.npy         [N], labels can be 0/1 or 1/2
        subjects.npy       [N], subject ids 1-8 or 0-7
        riem_features.npy  [N, 136]
    """
    def __init__(self, args=None):
        self.dataset_name = args.dataset_name
        self.args = args

        data_dir = f"./data/{self.dataset_name}"

        X = np.load(f"{data_dir}/X.npy").astype(np.float32)
        y = np.load(f"{data_dir}/labels.npy")
        subjects = np.load(f"{data_dir}/subjects.npy").astype(int)
        riem = np.load(f"{data_dir}/riem_features.npy").astype(np.float32)

        print("original data shape:", X.shape, "labels shape:", y.shape)
        print("original subjects shape:", subjects.shape, "riem shape:", riem.shape)

        if len(X) != len(y) or len(X) != len(subjects) or len(X) != len(riem):
            raise ValueError(
                "X, labels, subjects, and riem_features must have the same first dimension. "
                f"Got X={len(X)}, y={len(y)}, subjects={len(subjects)}, riem={len(riem)}"
            )

        self.paradigm = "MI"
        self.sample_rate = 250
        self.ch_num = X.shape[1]
        self.use_riem = True

        selected_subjects = np.atleast_1d(self.args.sub).astype(int)

        # run_experiment uses subject indices 0-7.
        # If subjects.npy uses 1-8, convert 0->1, ..., 7->8.
        available_subjects = np.unique(subjects)
        if available_subjects.min() == 1:
            selected_subjects = selected_subjects + 1

        mask = np.isin(subjects, selected_subjects)

        if not np.any(mask):
            raise ValueError(
                f"No trials found for selected subjects {selected_subjects}. "
                f"Available subjects: {available_subjects}"
            )

        X = X[mask]
        y = y[mask]
        riem = riem[mask]

        # Convert labels to 0/1 safely.
        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y).astype(np.int64)

        print("selected subjects:", selected_subjects)
        print("selected data shape:", X.shape, "selected labels shape:", y.shape)
        print("selected riem shape:", riem.shape)
        print("selected label counts:", np.bincount(y))

        self.X = X
        self.y = y
        self.riem = riem
        self.num_subjects = len(selected_subjects)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        sample = self.X[idx]
        riem_feat = self.riem[idx]
        label = self.y[idx]

        return (
            torch.tensor(sample, dtype=torch.float32),
            torch.tensor(riem_feat, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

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


from model.mlm_riem_alexmi2 import MIRepNetRiemannianConcat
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
    Interpolate original channels to MIRepNet channel template.
    x: [B, C_original, T]
    return: [B, C_template, T], usually [B, 45, T]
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
    x: [num_trials, num_channels, num_time_samples]

    In this script, train_loader and val_loader are processed separately,
    matching the no-leakage setting: train EA uses only train trials,
    test EA uses only test trials.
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


def get_channel_names(dataset):
    if dataset in ["AlexMI", "AlexMI2"]:
        return AlexMI_chn_names
    raise ValueError(f"Unknown dataset for this AlexMI riem script: {dataset}")


def process_and_replace_loader(loader, ischangechn, dataset):
    """
    Collect all samples from a split, apply EA and channel-template interpolation
    to EEG branch, while keeping offline Riemannian features aligned by trial.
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

    if ischangechn:
        print("before EEG processed:", processed_data.shape)
        channels_names = get_channel_names(dataset)
        processed_data = pad_missing_channels_diff(
            processed_data,
            use_channels_names,
            channels_names,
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
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "drop_last": loader.drop_last,
        "shuffle": isinstance(loader.sampler, torch.utils.data.RandomSampler),
    }

    return DataLoader(new_dataset, **loader_args)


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
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    if scheduler is not None:
        scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]
    epoch_loss = running_loss / max(len(train_loader), 1)
    accuracy = correct / max(total, 1) * 100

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
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / max(len(val_loader), 1)
    accuracy = correct / max(total, 1) * 100

    return epoch_loss, accuracy


def run_experiment(args, log_file):
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs("./result_alexmi2_riem_train70/log", exist_ok=True)
    os.makedirs("./result_alexmi2_riem_train70/acc", exist_ok=True)

    log_filename = f"./result_alexmi2_riem_train70/log/{args.dataset_name}_{args.model_name}_{now}_log.txt"
    csv_filename = f"./result_alexmi2_riem_train70/acc/{args.dataset_name}_{args.model_name}_{now}_results.csv"

    file_handler = open(log_filename, "w")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    dataset_subjects = {
        "AlexMI": 8,
        "AlexMI2": 8,
    }
    args.sub_num = dataset_subjects.get(args.dataset_name, 0)

    print("Using utils file:", __file__)
    print("dataset_name:", args.dataset_name, "sub_num:", args.sub_num)
    print("device:", device)

    if args.sub_num == 0:
        raise ValueError(
            f"Unknown dataset_name={args.dataset_name}. "
            "Use AlexMI or add it to dataset_subjects."
        )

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


def train_subject(args, subject, seed, device, log_file, file_handler=None):
    args.sub = [subject]
    dataset = EEGDataset(args=args)

    # Infer riem_dim from generated features to avoid hard-coding mistakes.
    inferred_riem_dim = dataset.riem.shape[1]
    if args.riem_dim != inferred_riem_dim:
        print(f"Warning: args.riem_dim={args.riem_dim}, inferred={inferred_riem_dim}. Using inferred value.")
        args.riem_dim = inferred_riem_dim

    if len(np.unique(dataset.y)) != args.num_classes:
        raise ValueError('Selected subject does not have the expected classes')
    indices = np.arange(len(dataset))
    stratify_labels = dataset.y if getattr(args, "stratify_split", False) else None

    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_split,
        random_state=seed,
        stratify=stratify_labels,
    )

    os.makedirs('./result_alexmi2_riem_train70/splits', exist_ok=True)
    np.savez_compressed(f'./result_alexmi2_riem_train70/splits/{args.dataset_name}_{args.model_name}_{args.run_id}_seed{seed}_index{subject}.npz',
                        train_local=train_idx, test_local=val_idx, train_labels=dataset.y[train_idx], test_labels=dataset.y[val_idx])
    train_data = Subset(dataset, train_idx)
    val_data = Subset(dataset, val_idx)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    train_loader = process_and_replace_loader(
        train_loader,
        ischangechn=True,
        dataset=args.dataset_name,
    )
    val_loader = process_and_replace_loader(
        val_loader,
        ischangechn=True,
        dataset=args.dataset_name,
    )

    model = MIRepNetRiemannianConcat(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        riem_dim=args.riem_dim,
        pretrain=None,
        freeze_backbone=args.freeze_backbone,
        riem_dropout=args.riem_dropout,
        fusion_dropout=args.fusion_dropout,
    ).to(device)

    checkpoint = torch.load(args.pretrain_path, map_location='cpu', weights_only=True)
    for key in ('state_dict', 'model_state_dict', 'model'):
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
            break
    current = model.backbone.state_dict()
    selected = {}
    for name, value in checkpoint.items():
        if name.startswith('module.'): name = name[7:]
        if name.startswith('backbone.'): name = name[9:]
        if name.startswith('clshead.'): continue
        if name in current and torch.is_tensor(value) and value.shape == current[name].shape:
            selected[name] = value
    required = [name for name in current if name.startswith('transformer.') or
                (name.startswith('embedding.') and not name.startswith('embedding.chan_embed.'))]
    missing = [name for name in required if name not in selected]
    if missing: raise ValueError(f'Incompatible pretrained backbone: {missing[:10]}')
    model.backbone.load_state_dict(selected, strict=False)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.register_forward_pre_hook(singleton_bn_pre)
            module.register_forward_hook(singleton_bn_post)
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
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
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
    print(f"Seed: {seed}, Subject: {subject}, train={len(train_data)}, test={len(val_data)}")

    for epoch in range(args.epochs):
        train_loss, train_acc, curr_lr = train(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scheduler,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        final_val_acc = val_acc

        msg = (
            f"Seed: {seed}, Subject: {subject}, Epoch: {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, "
            f"LR: {curr_lr:.6f}\n"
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

from datetime import datetime
import argparse
import os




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
    parser.add_argument("--riem_dim", type=int, default=136, help="AlexMI 16-channel upper-triangle log-cov dim")
    parser.add_argument("--riem_dropout", type=float, default=0.3)
    parser.add_argument("--fusion_dropout", type=float, default=0.5)
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze MIRepNet embedding+transformer")

    # Data loading and split
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split", type=float, default=0.3, help="0.3 means 70 percent train / 30 percent test")
    parser.add_argument(
        "--stratify_split",
        action="store_true",
        help="Optional: preserve class ratio in 70/30 split. Off by default to stay closer to original code.",
    )

    # Experiment repetition
    parser.add_argument("--num_exp", type=int, default=1)

    # Pretrained weights
    parser.add_argument("--pretrain_path", default="./weight/MIRepNet.pth")

    parser.add_argument('--project_dir', default=str(PROJECT_ROOT))
    args=parser.parse_args()
    if not 0 < args.val_split < 1 or args.epochs < 1 or args.batch_size < 1 or args.num_exp < 1:
        parser.error('Invalid split or training parameters')
    args.run_id=datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    return args


if __name__ == "__main__":
    print("Starting AlexMI MIRepNet + Riemannian Feature Fusion\n")
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    args.datasetchnname = []
    args.sub_num = 0

    os.makedirs("./result_alexmi2_riem_train70/log", exist_ok=True)
    experiment_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = open(
        f"./result_alexmi2_riem_train70/log/{args.dataset_name}_{args.model_name}_{experiment_time}_log.txt",
        "w",
    )

    try:
        run_experiment(args, log_file)
    finally:
        log_file.close()

    print("Experiment completed successfully")
