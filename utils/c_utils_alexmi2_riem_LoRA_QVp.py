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

from dataset_alexmi2_riem import EEGDataset
from model.mlm_riem_alexmi2 import MIRepNetRiemannianConcat
from utils.channel_list import *
import torch.nn.functional as F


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
    set_frozen_riem_modules_eval(model)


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
class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=8, alpha=16, dropout=0.05):
        super().__init__()

        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

        # Freeze original Linear layer
        for p in self.base.parameters():
            p.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Parameter(
            torch.empty(r, base_layer.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.empty(base_layer.out_features, r, device=device, dtype=dtype)
        )

        nn.init.normal_(self.lora_A, std=0.01)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base_out = self.base(x)

        lora_out = F.linear(
            F.linear(self.dropout(x), self.lora_A),
            self.lora_B
        )

        return base_out + self.scaling * lora_out


def configure_riem_lora_qvp(
    model,
    r=8,
    alpha=16,
    lora_dropout=0.05,
    train_riem_branch=True,
    train_fusion_head=True,
    log_file=None,
    file_handler=None,
):
    """
    Riemannian fusion + Pure LoRA-QVp.

    Freeze backbone.embedding and all original Transformer parameters.
    Insert LoRA into attention queries, values, and projection.
    Train LoRA parameters + riem_branch + fusion_head.
    """

    # 1. Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    backbone = model.backbone
    num_layers = len(backbone.transformer)

    # 2. Inject LoRA into queries, values, projection of every attention module
    target_modules = []

    for layer_idx, block in enumerate(backbone.transformer):
        for module_name, module in block.named_modules():
            if (
                hasattr(module, "queries")
                and hasattr(module, "values")
                and hasattr(module, "projection")
                and isinstance(module.queries, nn.Linear)
                and isinstance(module.values, nn.Linear)
                and isinstance(module.projection, nn.Linear)
            ):
                target_modules.append((layer_idx, module_name, module))

    if len(target_modules) == 0:
        raise RuntimeError(
            "No attention modules found for LoRA-QVp. "
            "Check whether the attention module has queries / values / projection."
        )

    for layer_idx, module_name, module in target_modules:
        module.queries = LoRALinear(
            module.queries,
            r=r,
            alpha=alpha,
            dropout=lora_dropout,
        )

        module.values = LoRALinear(
            module.values,
            r=r,
            alpha=alpha,
            dropout=lora_dropout,
        )

        module.projection = LoRALinear(
            module.projection,
            r=r,
            alpha=alpha,
            dropout=lora_dropout,
        )

    # 3. Train Riemannian MLP branch
    if train_riem_branch:
        for param in model.riem_branch.parameters():
            param.requires_grad = True

    # 4. Train fusion classifier
    if train_fusion_head:
        for param in model.fusion_head.parameters():
            param.requires_grad = True

    # backbone.clshead is not used in this fusion model, so keep it frozen.

    model._freeze_backbone_embedding = True
    model._freeze_backbone_transformer_until = num_layers

    # 这个旧 flag 保留，是为了让 set_frozen_riem_modules_eval() 继续生效
    model._riem_lora_qv = True

    # 新 flag，表示当前实验实际是 QVp
    model._riem_lora_qvp = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    msg = (
        f"\nRiemannian fusion + LoRA-QVp setting:\n"
        f"  Total Transformer layers: {num_layers}\n"
        f"  Frozen backbone embedding: True\n"
        f"  Frozen original Transformer parameters: True\n"
        f"  LoRA target: attention queries + values + projection\n"
        f"  LoRA rank r: {r}\n"
        f"  LoRA alpha: {alpha}\n"
        f"  LoRA dropout: {lora_dropout}\n"
        f"  Injected attention modules: {len(target_modules)}\n"
        f"  Injected LoRA Linear layers: {len(target_modules) * 3}\n"
        f"  Trainable riem_branch: {train_riem_branch}\n"
        f"  Trainable fusion_head: {train_fusion_head}\n"
        f"  Trainable backbone.clshead: False\n"
        f"  Trainable params: {trainable_params}/{total_params} "
        f"({trainable_params / total_params:.2%})\n"
    )

    print(msg)
    if log_file is not None:
        log_file.write(msg)
    if file_handler is not None:
        file_handler.write(msg)

    names_msg = "Trainable parameter names:\n"
    print(names_msg, end="")
    if log_file is not None:
        log_file.write(names_msg)
    if file_handler is not None:
        file_handler.write(names_msg)

    for name, param in model.named_parameters():
        if param.requires_grad:
            line = f"  {name}\n"
            print(line, end="")
            if log_file is not None:
                log_file.write(line)
            if file_handler is not None:
                file_handler.write(line)



def configure_riem_last_k_finetune(
    model,
    train_last_k=3,
    freeze_embedding=True,
    train_riem_branch=True,
    train_fusion_head=True,
    log_file=None,
    file_handler=None,
):
    """
    Riemannian fusion + partial fine-tuning.

    For depth=6 and train_last_k=3:
        Freeze backbone.embedding
        Freeze backbone.transformer layers 0,1,2
        Train backbone.transformer layers 3,4,5
        Train riem_branch
        Train fusion_head
    """

    # 1. Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    backbone = model.backbone
    num_layers = len(backbone.transformer)

    if train_last_k < 0 or train_last_k > num_layers:
        raise ValueError(
            f"train_last_k must be between 0 and {num_layers}, got {train_last_k}"
        )

    freeze_until = num_layers - train_last_k

    # 2. Embedding stays frozen in this experiment
    if not freeze_embedding:
        for param in backbone.embedding.parameters():
            param.requires_grad = True

    # 3. Unfreeze last K Transformer layers
    for layer_idx in range(freeze_until, num_layers):
        for param in backbone.transformer[layer_idx].parameters():
            param.requires_grad = True

    # 4. Train Riemannian branch
    if train_riem_branch:
        for param in model.riem_branch.parameters():
            param.requires_grad = True

    # 5. Train fusion classifier
    if train_fusion_head:
        for param in model.fusion_head.parameters():
            param.requires_grad = True

    # backbone.clshead is not used for final classification in this fusion model,
    # so we keep it frozen.

    model._freeze_backbone_embedding = freeze_embedding
    model._freeze_backbone_transformer_until = freeze_until

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    frozen_layer_msg = "None" if freeze_until == 0 else f"0 to {freeze_until - 1}"
    trainable_layer_msg = "None" if train_last_k == 0 else f"{freeze_until} to {num_layers - 1}"

    msg = (
        f"\nRiemannian fusion + Partial FT setting:\n"
        f"  Total Transformer layers: {num_layers}\n"
        f"  Frozen backbone embedding: {freeze_embedding}\n"
        f"  Frozen Transformer layers: {frozen_layer_msg}\n"
        f"  Trainable Transformer layers: {trainable_layer_msg}\n"
        f"  Trainable riem_branch: {train_riem_branch}\n"
        f"  Trainable fusion_head: {train_fusion_head}\n"
        f"  Trainable backbone.clshead: False\n"
        f"  Trainable params: {trainable_params}/{total_params} "
        f"({trainable_params / total_params:.2%})\n"
    )

    print(msg)
    if log_file is not None:
        log_file.write(msg)
    if file_handler is not None:
        file_handler.write(msg)

    names_msg = "Trainable parameter names:\n"
    print(names_msg, end="")
    if log_file is not None:
        log_file.write(names_msg)
    if file_handler is not None:
        file_handler.write(names_msg)

    for name, param in model.named_parameters():
        if param.requires_grad:
            line = f"  {name}\n"
            print(line, end="")
            if log_file is not None:
                log_file.write(line)
            if file_handler is not None:
                file_handler.write(line)


def set_frozen_riem_modules_eval(model):
    """
    Keep frozen MIRepNet modules in eval mode during training.

    For LoRA-QV:
    - frozen backbone stays eval
    - LoRA adapters stay train mode
    - riem_branch and fusion_head stay train mode
    """

    if hasattr(model, "_freeze_backbone_embedding") and model._freeze_backbone_embedding:
        model.backbone.embedding.eval()

    if hasattr(model, "_freeze_backbone_transformer_until"):
        for layer_idx in range(model._freeze_backbone_transformer_until):
            model.backbone.transformer[layer_idx].eval()

    # Re-enable LoRA modules' train mode, mainly for LoRA dropout.
    if hasattr(model, "_riem_lora_qv") and model._riem_lora_qv:
        for module in model.modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                module.train()




def run_experiment(args, log_file):
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs("./result/log", exist_ok=True)
    os.makedirs("./result/acc", exist_ok=True)

    log_filename = f"./result/log/{args.dataset_name}_{args.model_name}_{now}_log.txt"
    csv_filename = f"./result/acc/{args.dataset_name}_{args.model_name}_{now}_results.csv"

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

    indices = np.arange(len(dataset))
    stratify_labels = dataset.y if getattr(args, "stratify_split", False) else None

    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_split,
        random_state=seed,
        stratify=stratify_labels,
    )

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
        pretrain=args.pretrain_path,
        freeze_backbone=args.freeze_backbone,
        riem_dropout=args.riem_dropout,
        fusion_dropout=args.fusion_dropout,
    ).to(device)

    # Riemannian fusion + LoRA-QVp:
    # Freeze backbone embedding + all original Transformer parameters.
    # Train Q/V/projection LoRA adapters + riem_branch + fusion_head.

    configure_riem_lora_qvp(
        model,
        r=8,
        alpha=16,
        lora_dropout=0.05,
        train_riem_branch=True,
        train_fusion_head=True,
        log_file=log_file,
        file_handler=file_handler,
    )

    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adam":
        optimizer = optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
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
