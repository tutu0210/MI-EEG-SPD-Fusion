"""AlexMI2 binary covariance MLP only: within-subject stratified five-fold CV, 80% train / 20% test.
Uses the original per-trial cached 136-dimensional features; no EEG EA or pretraining.
Final-epoch reporting; inputs and original project files are read-only.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

# Do not create/update bytecode alongside any of the existing project source files.
sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project_dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--data_dir', type=Path, default=None)
    p.add_argument('--output_dir', type=Path, default=None)
    p.add_argument('--branch_mode', choices=['riem'], default='riem')
    p.add_argument('--subjects', type=int, nargs='+', default=None,
                   help='Actual IDs from subjects.npy, e.g. --subjects 1 8; default all')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight_decay', type=float, default=1e-6)
    p.add_argument('--optimizer', choices=['adam', 'sgd'], default='adam')
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--scheduler', choices=['cosine', 'step', 'none'], default='cosine')
    p.add_argument('--step_size', type=int, default=30)
    p.add_argument('--gamma', type=float, default=0.1)
    p.add_argument('--emb_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--val_split', type=float, default=0.2,
                   help='Must be 0.2: five-fold CV uses 80% training and 20% test')
    p.add_argument('--num_exp', type=int, default=1)
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--cpu_threads', type=int, default=4)
    p.add_argument('--save_checkpoints', action='store_true',
                   help='Save final-epoch state per subject; disabled to avoid large default output')
    args = p.parse_args(argv)
    for name in ('batch_size', 'epochs', 'num_exp', 'emb_size',
                 'step_size', 'cpu_threads'):
        if getattr(args, name) < 1:
            p.error(f'{name} must be positive')
    if args.num_workers < 0:
        p.error('num_workers must be nonnegative')
    if not 0 < args.val_split < 1:
        p.error('Require 0 < val_split < 1')
    if args.lr <= 0 or args.weight_decay < 0 or args.gamma <= 0:
        p.error('Invalid learning rate, weight decay, or scheduler gamma')
    if not 0 <= args.seed <= 2**32 - args.num_exp:
        p.error('Seeds must fit in the NumPy uint32 seed range')
    return args


def configure_project(project_dir):
    root = Path(project_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    return root


def resolve_path(path, root):
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RiemannianData:
    def __init__(self, data_dir):
        root = Path(data_dir)
        subject_path = root / 'subjects.npy'
        if not subject_path.exists():
            subject_path = root / 'subject.npy'
        self.paths = [root / 'riem_features.npy', root / 'labels.npy', subject_path]
        self.r = np.load(self.paths[0], mmap_mode='r', allow_pickle=False)
        raw_y = np.load(self.paths[1], allow_pickle=False).reshape(-1)
        raw_subjects = np.load(subject_path, allow_pickle=False).reshape(-1)
        if self.r.shape != (len(raw_y), 136) or len(raw_subjects) != len(raw_y):
            raise ValueError('Expected aligned features [N,136], labels [N], subjects [N]')
        self.subjects = raw_subjects.astype(np.int64)
        if not np.array_equal(raw_subjects, self.subjects) or (self.subjects < 1).any():
            raise ValueError('Expected actual positive integer subject IDs')
        self.label_values, self.y = np.unique(raw_y, return_inverse=True)
        if len(self.label_values) != 2:
            raise ValueError('Expected two classes')
        if np.issubdtype(raw_y.dtype, np.number) and not np.isfinite(raw_y).all():
            raise ValueError('Non-finite labels')
        self.ids = np.unique(self.subjects).tolist()

    def subject(self, sid):
        rows = np.flatnonzero(self.subjects == sid)
        r = np.array(self.r[rows], dtype=np.float32, copy=True)
        y = self.y[rows].astype(np.int64)
        if not len(rows) or not np.isfinite(r).all() or len(np.unique(y)) != 2:
            raise ValueError(f'Invalid features or labels for subject {sid}')
        return r, y, rows


class SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Keep original BN behaviour except a size-one training tail uses running stats."""
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


class RiemannianOnly(nn.Module):
    def __init__(self, emb_size=256):
        super().__init__()
        self.riem_branch = nn.Sequential(
            nn.Linear(136, 256), SingletonSafeBatchNorm1d(256), nn.ELU(),
            nn.Dropout(0.3), nn.Linear(256, emb_size),
            SingletonSafeBatchNorm1d(emb_size), nn.ELU())
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(emb_size), nn.Dropout(0.5), nn.Linear(emb_size, 2))

    def forward(self, unused_x, riem, unused_t=None):
        if riem.ndim != 2 or riem.shape[1] != 136:
            raise ValueError('Expected covariance log features [B,136]')
        features = self.riem_branch(riem)
        return features, self.fusion_head(features)


def make_loader(x, r, t, y, args, training):
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(r, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.num_workers, drop_last=False)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    probabilities, truths = [], []
    with torch.set_grad_enabled(training):
        for x, r, t, y in loader:
            x, r, t, y = (v.to(device) for v in (x, r, t, y))
            if training:
                optimizer.zero_grad(set_to_none=True)
            _, logits = model(x, r, t)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite fusion loss')
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
            if not training:
                probabilities.append(logits.softmax(1).cpu().numpy())
                truths.append(y.cpu().numpy())
    return dict(loss=loss_sum/count, acc=100.0*correct/count,
                probabilities=None if training else np.concatenate(probabilities),
                labels=None if training else np.concatenate(truths))


def write_csv(path, fieldnames, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with Path(path).open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=str)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    args = parse_args(argv)
    if abs(args.val_split - 0.2) > 1e-12:
        raise ValueError('Five-fold CV requires --val_split 0.2')
    root = configure_project(args.project_dir)
    data = RiemannianData(resolve_path(args.data_dir or Path('data/AlexMI2'), root))
    subjects = args.subjects if args.subjects is not None else data.ids
    if len(set(subjects)) != len(subjects) or not set(subjects).issubset(data.ids):
        raise ValueError('Invalid or duplicate subject IDs')
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in the active interpreter')
    output = resolve_path(args.output_dir or Path('result_alexmi2_riem_only_train80_5fold'), root)
    run_dir = output / f'{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_riem_only'
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ('splits', 'predictions', 'checkpoints'):
        (run_dir / name).mkdir()
    config = dict(vars(args), device=str(device), folds=5, method='covariance_only_CE',
                  dataset='AlexMI2', num_classes=2, covariance_feature_dim=136,
                  data_dir_resolved=str(resolve_path(args.data_dir or Path('data/AlexMI2'), root)),
                  split='within-subject StratifiedKFold(shuffle=True), sessions pooled',
                  reporting='final epoch; each trial tested exactly once per seed',
                  seed_policy='same initialization seed for every subject and fold; independent fresh models',
                  feature_protocol='original fixed per-trial covariance log features, no EA or fold-fitted normalization',
                  actual_subject_ids=subjects, label_values=data.label_values.tolist(),
                  source_sha256=sha256(Path(__file__)),
                  input_files=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in data.paths],
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  python_executable=sys.executable, python_version=__import__('platform').python_version(),
                  platform=__import__('platform').platform(),
                  cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  data_sha256={str(p): sha256(p) for p in data.paths})
    write_json(run_dir / 'config.json', config)
    fold_results, subject_results, predictions, epochs = [], [], [], []
    def save_rows(name, rows):
        if rows:
            write_csv(run_dir / name, list(rows[0]), rows)
    with (run_dir / 'train.log').open('w', encoding='utf-8') as log:
        def report(message):
            print(message, flush=True)
            log.write(message + '\n')
            log.flush()
        report(f'Output: {run_dir}; device={device}; mode=riem_only')
        report(f'AlexMI2 covariance shape={data.r.shape}; subjects={subjects}; labels={data.label_values.tolist()}')
        report('Cached 136-dimensional features only; no MIRepNet, EA, AUX or OGM. Final-epoch reporting.')
        try:
            for seed in range(args.seed, args.seed + args.num_exp):
                for sid in subjects:
                    riem, y, global_rows = data.subject(sid)
                    if np.bincount(y, minlength=2).min() < 5:
                        raise ValueError('Each class must have at least five trials')
                    seen = np.zeros(len(y), dtype=np.int64)
                    oof = np.full(len(y), -1, dtype=np.int64)
                    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    for fold, (train_idx, test_idx) in enumerate(splitter.split(riem, y), 1):
                        set_seed(seed)
                        assert not np.intersect1d(train_idx, test_idx).size
                        seen[test_idx] += 1
                        tag = f'seed{seed}_sub{sid:02d}_fold{fold}'
                        np.savez_compressed(run_dir / 'splits' / f'{tag}.npz',
                            train_local=train_idx, test_local=test_idx,
                            train_global=global_rows[train_idx], test_global=global_rows[test_idx],
                            train_labels=y[train_idx], test_labels=y[test_idx])
                        tx = np.zeros((len(train_idx), 0), dtype=np.float32)
                        vx = np.zeros((len(test_idx), 0), dtype=np.float32)
                        empty = np.zeros((len(y), 0), dtype=np.float32)
                        train_loader = make_loader(tx, riem[train_idx], empty[train_idx], y[train_idx], args, True)
                        test_loader = make_loader(vx, riem[test_idx], empty[test_idx], y[test_idx], args, False)
                        model = RiemannianOnly(args.emb_size).to(device)
                        parameters = [p for p in model.parameters() if p.requires_grad]
                        if args.optimizer == 'adam':
                            optimizer = torch.optim.Adam(parameters, lr=args.lr, weight_decay=args.weight_decay)
                        else:
                            optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
                        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
                            if args.scheduler == 'cosine' else torch.optim.lr_scheduler.StepLR(optimizer, args.step_size, args.gamma)
                            if args.scheduler == 'step' else None)
                        report(f'{tag}: train={len(train_idx)}, test={len(test_idx)}')
                        for epoch in range(1, args.epochs + 1):
                            tr = run_epoch(model, train_loader, device, optimizer)
                            te = run_epoch(model, test_loader, device)
                            epochs.append(dict(seed=seed, subject_id=sid, fold=fold, epoch=epoch,
                                train_acc=tr['acc'], test_acc=te['acc'], train_loss=tr['loss'], test_loss=te['loss']))
                            if scheduler is not None:
                                scheduler.step()
                            save_rows('epochs.csv', epochs)
                            report(f'{tag} epoch {epoch}/{args.epochs}: train={tr["acc"]:.2f}% test={te["acc"]:.2f}%')
                        np.testing.assert_array_equal(te['labels'], y[test_idx])
                        probs = te['probabilities']
                        pred = probs.argmax(axis=1)
                        oof[test_idx] = pred
                        for row, label, prediction, p in zip(global_rows[test_idx], y[test_idx], pred, probs):
                            predictions.append(dict(seed=seed, subject_id=sid, fold=fold, global_row=int(row),
                                label=int(label), prediction=int(prediction), p0=float(p[0]), p1=float(p[1])))
                        fold_results.append(dict(seed=seed, subject_id=sid, fold=fold, train_n=len(train_idx),
                            test_n=len(test_idx), final_epoch=args.epochs, test_acc=te['acc'], test_loss=te['loss']))
                        save_rows('fold_results.csv', fold_results)
                        save_rows('oof_predictions.csv', predictions)
                        if args.save_checkpoints:
                            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, run_dir / 'checkpoints' / f'{tag}.pth')
                        del model, optimizer, scheduler, parameters, train_loader, test_loader, tx, vx
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()
                    np.testing.assert_array_equal(seen, np.ones(len(y), dtype=np.int64))
                    acc = float(100 * np.mean(oof == y))
                    subject_results.append(dict(seed=seed, subject_id=sid, oof_n=len(y), oof_acc=acc))
                    save_rows('subject_results.csv', subject_results)
                    report(f'Subject {sid} five-fold OOF accuracy: {acc:.2f}%')
            summaries = []
            for seed in range(args.seed, args.seed + args.num_exp):
                for fold in range(1, 6):
                    rows = [r for r in fold_results if r['seed'] == seed and r['fold'] == fold]
                    summaries.append(dict(seed=seed, fold=str(fold), mean_subject_acc=float(np.mean([r['test_acc'] for r in rows]))))
                rows = [r for r in subject_results if r['seed'] == seed]
                summaries.append(dict(seed=seed, fold='OOF', mean_subject_acc=float(np.mean([r['oof_acc'] for r in rows]))))
            save_rows('results.csv', summaries)
            mean_acc = float(np.mean([r['oof_acc'] for r in subject_results]))
            write_json(run_dir / 'status.json', dict(status='complete', mean_oof_acc=mean_acc, completed_folds=len(fold_results)))
            report(f'Completed: mean subject OOF accuracy={mean_acc:.4f}%; summary={run_dir / "results.csv"}')
        except BaseException as exc:
            write_json(run_dir / 'status.json', dict(status='failed', error=repr(exc), completed_folds=len(fold_results)))
            raise
    return run_dir


if __name__ == '__main__':
    main()
