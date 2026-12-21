import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from utils.channel_list import *
import random
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
import torch.nn as nn
from dataset import EEGDataset
from model.mlm import mlm_mask
from model.prompt_mirepnet import PromptMIRepNet
from torch.utils.data import TensorDataset

import os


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

    W = np.zeros((num_target, C))
    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights

    padded = np.zeros((B, num_target, T))
    for b in range(B):
        padded[b] = W @ x[b]

    return padded


def EA(x):
    """
    Parameters
    ----------
    x : numpy array
        data of shape (num_samples, num_channels, num_time_samples)

    Returns
    ----------
    XEA : numpy array
        data of shape (num_samples, num_channels, num_time_samples)
    """
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    return XEA


def process_and_replace_loader(loader, ischangechn, dataset):
    all_data = []
    all_labels = []
    for i in range(len(loader.dataset)):
        data, label = loader.dataset[i]
        all_data.append(data.numpy())
        all_labels.append(label)

    data_np = np.stack(all_data, axis=0)
    labels_tensor = torch.stack(all_labels)

    processed_data = EA(data_np).astype(np.float32)

    if ischangechn:
        print("before processed：", processed_data.shape)
        if dataset == 'BNCI2014001':
            channels_names = BNCI2014001_chn_names
        elif dataset == 'BNCI2014004':
            channels_names = BNCI2014004_chn_names
        elif dataset == 'BNCI2014001-4':
            channels_names = BNCI2014001_chn_names
        elif dataset == 'AlexMI':
            channels_names = AlexMI_chn_names
        elif dataset == 'BNCI2015001':
            channels_names = BNCI2015001_chn_names
        elif dataset == "3ClassMI":
            channels_names = Your3ClassMI_chn_names

        processed_data = pad_missing_channels_diff(processed_data, use_channels_names, channels_names)
        print("after processed：", processed_data.shape)
    new_dataset = TensorDataset(
        torch.from_numpy(processed_data).float(),
        labels_tensor
    )

    loader_args = {
        'batch_size': loader.batch_size,
        'num_workers': loader.num_workers,
        'pin_memory': loader.pin_memory,
        'drop_last': loader.drop_last,
        'shuffle': isinstance(loader.sampler, torch.utils.data.RandomSampler)
    }

    return torch.utils.data.DataLoader(new_dataset, **loader_args)


def train(model, train_loader, criterion, optimizer, device, scheduler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for data, labels in train_loader:
        data, labels = data.to(device), labels.to(device)

        _, outputs = model(data)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    scheduler.step()

    current_lr = optimizer.param_groups[0]['lr']

    epoch_loss = running_loss / len(train_loader)
    accuracy = correct / total * 100

    return epoch_loss, accuracy, current_lr


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, labels in val_loader:
            data, labels = data.to(device), labels.to(device)
            _, outputs = model(data)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(val_loader)
    accuracy = correct / total * 100
    return epoch_loss, accuracy


def run_experiment(args, log_file):
    """Run complete experiment pipeline with configurable hyperparameters"""
    if args.model_name.lower() in ["prompt-mirepnet", "promptmirepnet"]:
        return run_prompt_loso_experiment(args, log_file)

    # Set up experiment tracking
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"./result/log/{args.dataset_name}_{args.model_name}_{now}_log.txt"
    csv_filename = f"./result/acc/{args.dataset_name}_{args.model_name}_{now}_results.csv"

    # Create log file handler
    os.makedirs(os.path.dirname(log_filename), exist_ok=True)
    file_handler = open(log_filename, 'w')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []

    # Dataset configuration
    dataset_subjects = {
        'BNCI2014001': 9,
        'BNCI2015001': 12,
        'BNCI2014004': 9,
        'BNCI2014001-4': 9,
        'AlexMI': 8,
        '3ClassMI': 25
    }
    args.sub_num = dataset_subjects.get(args.dataset_name, 0)

    # Seed iteration
    for seed_offset in range(args.num_exp):
        seed = seed_offset + 666
        set_seed(seed)
        subject_results = {}

        # Subject iteration
        for subject in range(args.sub_num):
            log_message = f"Starting Subject {subject}: Seed {seed}\n"
            log_file.write(log_message)
            file_handler.write(log_message)
            val_acc = train_subject(args, subject, seed, device, log_file)
            subject_results[subject] = val_acc

        results.append([seed] + list(subject_results.values()))

    save_results(results, args.sub_num, csv_filename)
    file_handler.close()


def train_subject(args, subject, seed, device, log_file):
    """Train and validate model for single subject with configurable hyperparams"""
    # Prepare dataset
    args.sub = [subject]
    dataset = EEGDataset(args=args)
    train_data, val_data = train_test_split(dataset, test_size=args.val_split, random_state=seed)

    # Configure data loaders
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # Preprocess data
    train_loader = process_and_replace_loader(
        train_loader,
        ischangechn=True,
        dataset=args.dataset_name
    )
    val_loader = process_and_replace_loader(
        val_loader,
        ischangechn=True,
        dataset=args.dataset_name
    )

    # Initialize model
    model = mlm_mask(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        pretrainmode=False,
        pretrain=args.pretrain_path
    ).to(device)

    # Set up training components
    criterion = nn.CrossEntropyLoss()

    if args.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )

    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs
        )
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma
        )
    else:
        scheduler = None

    final_val_acc = 0.0
    print(f"Seed: {seed}, Subject: {subject}\n")
    # Training loop
    for epoch in range(args.epochs):
        # Training phase
        train_loss, train_acc, curr_lr = train(
            model, train_loader, criterion,
            optimizer, device, scheduler
        )

        # Validation phase
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        final_val_acc = val_acc

        # Log epoch results
        log_file.write(
            f"Seed: {seed}, Subject: {subject}, Epoch: {epoch + 1}\n"
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}, "
            f"LR: {curr_lr:.6f}\n"
        )

    return final_val_acc


def save_results(results, subject_count, filename):
    """Save experiment results to CSV file"""
    columns = ["Seed"] + [f"Subject_{i}_Acc" for i in range(subject_count)]
    results_df = pd.DataFrame(results, columns=columns)

    # Calculate summary statistics
    results_df['Seed_Avg_Acc'] = results_df.iloc[:, 1:].mean(axis=1)
    subject_avg = results_df.iloc[:, 1:-1].mean(axis=0)
    seed_avg = results_df['Seed_Avg_Acc'].mean()

    # Add summary row
    summary_row = ['Average'] + subject_avg.tolist() + [seed_avg]
    results_df.loc[len(results_df)] = summary_row

    # Save to CSV
    results_df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")

def load_processed_subject_dataset(args, subject_id):
    old_sub = getattr(args, "sub", None)

    args.sub = [subject_id]
    raw_dataset = EEGDataset(args=args)

    loader = DataLoader(
        raw_dataset,
        batch_size=len(raw_dataset),
        shuffle=False,
        num_workers=0
    )

    loader = process_and_replace_loader(
        loader,
        ischangechn=True,
        dataset=args.dataset_name
    )

    x, y = loader.dataset.tensors

    if old_sub is not None:
        args.sub = old_sub

    return TensorDataset(x.float(), y.long())


def sample_episode(dataset, num_classes, k_shot, query_per_class, device):
    x_all, y_all = dataset.tensors

    support_idx = []
    query_idx = []

    for c in range(num_classes):
        idx = torch.where(y_all == c)[0]

        if len(idx) < k_shot + query_per_class:
            raise ValueError(
                f"Class {c} has only {len(idx)} trials, "
                f"but need {k_shot + query_per_class}."
            )

        perm = idx[torch.randperm(len(idx))]
        support_idx.append(perm[:k_shot])
        query_idx.append(perm[k_shot:k_shot + query_per_class])

    support_idx = torch.cat(support_idx)
    query_idx = torch.cat(query_idx)

    x_support = x_all[support_idx].to(device)
    y_support = y_all[support_idx].to(device)

    x_query = x_all[query_idx].to(device)
    y_query = y_all[query_idx].to(device)

    return x_support, y_support, x_query, y_query

def make_eval_episode(
    dataset,
    num_classes,
    k_shot,
    device,
    split_seed
):
    """
    为验证或测试被试生成固定的 support/query 划分。

    每类：
        K 个 trial 作为 support
        剩余 trial 全部作为 query

    split_seed 保证：
        同一验证被试在不同 epoch 使用完全相同的 support/query；
        测试被试最终只生成一次划分。
    """
    x_all, y_all = dataset.tensors

    support_idx = []
    query_idx = []

    generator = torch.Generator()
    generator.manual_seed(int(split_seed))

    for c in range(num_classes):
        idx = torch.where(y_all == c)[0]

        if len(idx) <= k_shot:
            raise ValueError(
                f"Class {c} has only {len(idx)} trials, "
                f"but k_shot={k_shot}."
            )

        perm_order = torch.randperm(
            len(idx),
            generator=generator
        )
        perm = idx[perm_order]

        support_idx.append(perm[:k_shot])
        query_idx.append(perm[k_shot:])

    support_idx = torch.cat(support_idx)
    query_idx = torch.cat(query_idx)

    x_support = x_all[support_idx].to(device)
    y_support = y_all[support_idx].to(device)

    x_query = x_all[query_idx].to(device)
    y_query = y_all[query_idx].to(device)

    return x_support, y_support, x_query, y_query

@torch.no_grad()
def evaluate_prompt_episode(model, episode):
    """
    在一个已经固定的 support/query episode 上评估。
    """
    model.eval()

    x_support, y_support, x_query, y_query = episode

    prompt = model.generate_prompt(x_support)
    logits = model.forward_query(x_query, prompt)

    pred = logits.argmax(dim=1)

    correct = (pred == y_query).sum().item()
    total = y_query.size(0)

    acc = correct / total * 100.0

    return acc

def run_prompt_loso_experiment(args, log_file):
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    dataset_subjects = {
        '3ClassMI': 25
    }

    args.sub_num = dataset_subjects.get(
        args.dataset_name,
        25
    )

    results = []
    fold_details = []

    for seed_offset in range(args.num_exp):
        seed = seed_offset + 666
        set_seed(seed)

        subject_accs = []

        for test_subject in range(
            1,
            args.sub_num + 1
        ):
            # 循环选择验证被试：
            # Test 1 -> Val 2
            # Test 2 -> Val 3
            # ...
            # Test 25 -> Val 1
            val_subject = (
                test_subject % args.sub_num
            ) + 1

            log_file.write(
                f"\n====================================\n"
                f"Prompt-MIRepNet nested LOSO\n"
                f"Seed: {seed}\n"
                f"Test Subject: {test_subject}\n"
                f"Validation Subject: {val_subject}\n"
                f"====================================\n"
            )

            (
                test_acc,
                best_val_acc,
                best_epoch
            ) = train_prompt_loso_subject(
                args=args,
                test_subject=test_subject,
                val_subject=val_subject,
                seed=seed,
                device=device,
                log_file=log_file
            )

            subject_accs.append(test_acc)

            fold_details.append({
                "Seed": seed,
                "TestSubject": test_subject,
                "ValSubject": val_subject,
                "BestEpoch": best_epoch,
                "BestValAcc": best_val_acc,
                "FinalTestAcc": test_acc
            })

        avg_acc = np.mean(subject_accs)

        results.append(
            [seed] + subject_accs + [avg_acc]
        )

    os.makedirs(
        "../result3/acc",
        exist_ok=True
    )

    # 每个 seed 的 25 个测试被试结果
    columns = (
        ["Seed"]
        + [
            f"Subject_{i}_Acc"
            for i in range(1, args.sub_num + 1)
        ]
        + ["Avg"]
    )

    results_df = pd.DataFrame(
        results,
        columns=columns
    )

    result_path = (
        f"./result3/acc/"
        f"{args.dataset_name}_"
        f"PromptMIRepNet_results.csv"
    )

    results_df.to_csv(
        result_path,
        index=False
    )

    # 额外保存每个 fold 的验证信息
    details_df = pd.DataFrame(fold_details)

    details_path = (
        f"./result3/acc/"
        f"{args.dataset_name}_"
        f"PromptMIRepNet_fold_details.csv"
    )

    details_df.to_csv(
        details_path,
        index=False
    )

    print(
        f"Prompt-MIRepNet results saved to {result_path}"
    )
    print(
        f"Fold details saved to {details_path}"
    )


def train_prompt_loso_subject(
    args,
    test_subject,
    val_subject,
    seed,
    device,
    log_file
):
    """
    一个外层 fold：

        test_subject：最终测试被试
        val_subject：选择最佳 epoch 的验证被试
        其他被试：episodic meta-training

    最终 test subject 只评估一次。
    """

    # 让不同 test fold 独立且可复现
    fold_seed = seed * 1000 + test_subject
    set_seed(fold_seed)

    # 同时排除 test subject 和 validation subject
    train_subjects = [
        s for s in range(1, args.sub_num + 1)
        if s not in (test_subject, val_subject)
    ]

    print(
        f"\n[Fold setup] "
        f"Test subject={test_subject}, "
        f"Val subject={val_subject}, "
        f"Train subjects={len(train_subjects)}"
    )

    log_file.write(
        f"\n[Fold setup] "
        f"TestSubject={test_subject}, "
        f"ValSubject={val_subject}, "
        f"TrainSubjects={train_subjects}\n"
    )

    subject_cache = {}

    # -------------------------
    # 1. 初始化 Frozen MIRepNet
    # -------------------------
    backbone = mlm_mask(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        pretrainmode=False,
        pretrain=args.pretrain_path
    ).to(device)

    model = PromptMIRepNet(
        mirepnet=backbone,
        num_classes=args.num_classes,
        prompt_len=args.prompt_len,
        embed_dim=args.emb_size,
        dropout=args.prompt_dropout,
        lambda_prompt=args.lambda_prompt
    ).to(device)

    optimizer = optim.AdamW(
        list(model.prompt_generator.parameters())
        + list(model.classifier.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # -------------------------
    # 2. 固定 validation episode
    # -------------------------
    val_dataset = load_processed_subject_dataset(
        args,
        val_subject
    )

    val_episode = make_eval_episode(
        dataset=val_dataset,
        num_classes=args.num_classes,
        k_shot=args.k_shot,
        device=device,
        split_seed=fold_seed + 100000
    )

    # -------------------------
    # 3. 最佳验证模型记录
    # -------------------------
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    best_prompt_state = None
    best_classifier_state = None

    # -------------------------
    # 4. Epoch 训练
    # -------------------------
    for epoch in range(args.epochs):
        model.train()

        total_loss = 0.0
        total_correct = 0
        total_num = 0

        for step in range(args.steps_per_epoch):
            optimizer.zero_grad()

            batch_loss = 0.0

            for _ in range(args.episodes_per_batch):
                # 只从 23 个 train subjects 中选
                sid = random.choice(train_subjects)

                if sid not in subject_cache:
                    subject_cache[sid] = (
                        load_processed_subject_dataset(args, sid)
                    )

                x_s, y_s, x_q, y_q = sample_episode(
                    subject_cache[sid],
                    args.num_classes,
                    args.k_shot,
                    args.query_per_class,
                    device
                )

                logits, loss = model.forward_episode(
                    x_s,
                    y_s,
                    x_q,
                    y_q
                )

                # 累积多个 episode 的平均梯度
                loss = loss / args.episodes_per_batch
                loss.backward()

                batch_loss += loss.item()

                pred = logits.argmax(dim=1)
                total_correct += (
                    pred == y_q
                ).sum().item()
                total_num += y_q.size(0)

            optimizer.step()
            total_loss += batch_loss

        train_acc = total_correct / total_num * 100.0
        mean_loss = total_loss / args.steps_per_epoch

        # -------------------------
        # 5. 每个 epoch 后只验证
        # 不访问 test subject
        # -------------------------
        val_acc = evaluate_prompt_episode(
            model,
            val_episode
        )

        improved = (
            val_acc > best_val_acc + args.min_delta
        )

        if improved:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            # 只保存可训练模块即可
            # Frozen backbone 始终没有变化
            best_prompt_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.prompt_generator.state_dict().items()
            }

            best_classifier_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.classifier.state_dict().items()
            }

        else:
            epochs_without_improvement += 1

        log_message = (
            f"Seed: {seed}, "
            f"TestSubject: {test_subject}, "
            f"ValSubject: {val_subject}, "
            f"Epoch: {epoch + 1}, "
            f"Loss: {mean_loss:.4f}, "
            f"TrainQueryAcc: {train_acc:.2f}%, "
            f"ValAcc: {val_acc:.2f}%, "
            f"BestValAcc: {best_val_acc:.2f}%, "
            f"BestEpoch: {best_epoch}\n"
        )

        log_file.write(log_message)
        log_file.flush()

        print(
            f"[Prompt-MIRepNet] "
            f"TestSub {test_subject}, "
            f"ValSub {val_subject}, "
            f"Epoch {epoch + 1}, "
            f"Train {train_acc:.2f}%, "
            f"Val {val_acc:.2f}%, "
            f"BestEpoch {best_epoch}"
        )

        # -------------------------
        # 6. Early stopping
        # -------------------------
        if (
            args.patience > 0
            and epochs_without_improvement >= args.patience
        ):
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"Best epoch: {best_epoch}, "
                f"Best val acc: {best_val_acc:.2f}%"
            )

            log_file.write(
                f"Early stopping at epoch {epoch + 1}. "
                f"BestEpoch={best_epoch}, "
                f"BestValAcc={best_val_acc:.2f}%\n"
            )
            break

    if best_prompt_state is None:
        raise RuntimeError(
            "No best validation model was saved."
        )

    # -------------------------
    # 7. 恢复最佳验证 epoch 模型
    # -------------------------
    model.prompt_generator.load_state_dict(
        best_prompt_state
    )
    model.classifier.load_state_dict(
        best_classifier_state
    )

    # -------------------------
    # 8. 最终才读取并测试 test subject
    # -------------------------
    test_dataset = load_processed_subject_dataset(
        args,
        test_subject
    )

    # 最终只生成一次测试 support/query
    test_episode = make_eval_episode(
        dataset=test_dataset,
        num_classes=args.num_classes,
        k_shot=args.k_shot,
        device=device,
        split_seed=fold_seed + 200000
    )

    # 最终只评估一次
    test_acc = evaluate_prompt_episode(
        model,
        test_episode
    )

    final_message = (
        f"\n[Final Test] "
        f"Seed={seed}, "
        f"TestSubject={test_subject}, "
        f"ValSubject={val_subject}, "
        f"BestEpoch={best_epoch}, "
        f"BestValAcc={best_val_acc:.2f}%, "
        f"FinalTestAcc={test_acc:.2f}%\n"
    )

    print(final_message)
    log_file.write(final_message)
    log_file.flush()

    return test_acc, best_val_acc, best_epoch









