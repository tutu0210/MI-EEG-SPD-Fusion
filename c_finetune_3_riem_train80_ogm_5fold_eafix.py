"""Branch diagnostics and auxiliary-head OGM adaptation: 80% train, 20% test, stratified five-fold CV.

Run this NEW file from the existing MIRepNet project. Input files are read-only.
Defaults use within-subject stratified five-fold cross-validation, retaining independent EA, full fine-tuning,
and final-epoch reporting. Subject IDs are corrected to the actual IDs in subjects.npy.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

# Do not create/update bytecode alongside any of the existing project source files.
sys.dont_write_bytecode = True

import numpy as np
import torch
from scipy.linalg import fractional_matrix_power
from sklearn.model_selection import train_test_split, StratifiedKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project_dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--data_dir', type=Path, default=None)
    p.add_argument('--output_dir', type=Path, default=None)
    p.add_argument('--pretrain_path', type=Path, default=Path('weight/MIRepNet.pth'))
    p.add_argument('--branch_mode', choices=['dual'], default='dual',
                   help='dual is a corrected-subject-ID baseline using the same pipeline')
    p.add_argument('--subjects', type=int, nargs='+', default=None,
                   help='Actual IDs from subjects.npy, e.g. --subjects 1 25; default all')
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
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--temporal_hidden', type=int, default=128)
    p.add_argument('--temporal_dropout', type=float, default=0.3)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--val_split', type=float, default=0.2,
                   help='Must be 0.2: five-fold CV uses 80% training and 20% test')
    p.add_argument('--num_exp', type=int, default=1)
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--ea_mode', choices=['independent', 'train'], default='independent',
                   help='independent matches old batch-transductive EA; train uses train reference only')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--cpu_threads', type=int, default=4)
    p.add_argument('--save_checkpoints', action='store_true',
                   help='Save final-epoch state per subject; disabled to avoid large default output')
    p.add_argument('--ogm_mode', choices=['diagnose', 'aux', 'ogm'], default='ogm')
    p.add_argument('--aux_weight', type=float, default=0.1)
    p.add_argument('--ogm_alpha', type=float, default=0.1)
    p.add_argument('--ogm_start_epoch', type=int, default=3)
    args = p.parse_args(argv)
    if not np.isfinite(args.aux_weight) or args.aux_weight <= 0:
        p.error('aux_weight must be finite and positive')
    if not np.isfinite(args.ogm_alpha) or args.ogm_alpha < 0 or args.ogm_start_epoch < 1:
        p.error('Invalid OGM alpha or start epoch')
    for name in ('batch_size', 'epochs', 'num_exp', 'emb_size', 'depth', 'temporal_hidden',
                 'step_size', 'cpu_threads'):
        if getattr(args, name) < 1:
            p.error(f'{name} must be positive')
    if args.emb_size % 8 or args.num_workers < 0:
        p.error('emb_size must be divisible by 8 and num_workers must be nonnegative')
    if not 0 < args.val_split < 1 or not 0 <= args.temporal_dropout < 1:
        p.error('Require 0 < val_split < 1 and 0 <= temporal_dropout < 1')
    if args.lr <= 0 or args.weight_decay < 0 or args.gamma <= 0:
        p.error('Invalid learning rate, weight decay, or scheduler gamma')
    if not 0 <= args.seed <= 2**32 - args.num_exp:
        p.error('Seeds must fit in the NumPy uint32 seed range')
    return args


def configure_project(project_dir):
    root = Path(project_dir).resolve()
    for name in ('model/mlm.py', 'utils/channel_list.py', 'prepare_riem_features.py'):
        if not (root / name).is_file():
            raise FileNotFoundError(f'Missing project dependency: {root / name}')
    sys.path.insert(0, str(root))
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


class ThreeBranchData:
    """One common row index selects EEG, cached global features, labels, and subjects."""
    def __init__(self, data_dir):
        root = Path(data_dir)
        subject_path = root / 'subjects.npy'
        if not subject_path.exists():
            subject_path = root / 'subject.npy'
        self.paths = [root / 'X.npy', root / 'labels.npy', subject_path,
                      root / 'riem_features.npy']
        self.x = np.load(self.paths[0], mmap_mode='r', allow_pickle=False)
        raw_y = np.load(self.paths[1], allow_pickle=False).reshape(-1)
        raw_subjects = np.load(subject_path, allow_pickle=False).reshape(-1)
        self.r = np.load(self.paths[3], mmap_mode='r', allow_pickle=False)
        if self.x.ndim != 3 or self.x.shape[1] != 20 or self.x.shape[2] < 99:
            raise ValueError(f'Expected X [N,20,T>=99], found {self.x.shape}')
        if len(raw_y) != len(self.x) or len(raw_subjects) != len(self.x):
            raise ValueError('EEG, label and subject row counts do not match')
        if self.r.shape != (len(self.x), 210):
            raise ValueError(f'Expected cached global features [N,210], found {self.r.shape}')
        self.subjects = raw_subjects.astype(np.int64)
        if not np.array_equal(raw_subjects, self.subjects) or (self.subjects < 1).any():
            raise ValueError('Expected actual positive integer subject IDs (1-based)')
        self.label_values, self.y = np.unique(raw_y, return_inverse=True)
        if len(self.label_values) != 3:
            raise ValueError(f'Expected exactly three labels, found {self.label_values}')
        if np.issubdtype(raw_y.dtype, np.number) and not np.isfinite(raw_y).all():
            raise ValueError('Non-finite labels')
        self.ids = np.unique(self.subjects).tolist()

    def subject(self, subject_id):
        rows = np.flatnonzero(self.subjects == subject_id)
        if not len(rows):
            raise ValueError(f'Unknown subject {subject_id}; available IDs: {self.ids}')
        x = np.array(self.x[rows], dtype=np.float32, copy=True)
        r = np.array(self.r[rows], dtype=np.float32, copy=True)
        y = self.y[rows].astype(np.int64)
        if not np.isfinite(x).all() or not np.isfinite(r).all():
            raise ValueError(f'Non-finite input in subject {subject_id}')
        if len(np.unique(y)) != 3:
            raise ValueError(f'Subject {subject_id} does not contain all three classes')
        return x, r, y, rows


def temporal_cov_features(x):
    """Per-trial, pre-EA features; no statistics are fitted across trials.

    Use the SAME existing covariance function as prepare_riem_features.py.
    For 751 samples the half-open windows are [0,375) and [375,751).
    No truncation, averaging, overlapping windows, or additional filtering.
    """
    from prepare_riem_features import log_euclidean_cov_feature
    if x.ndim != 3 or x.shape[1] != 20 or x.shape[2] < 4 or len(x) == 0:
        raise ValueError('Expected nonempty EEG [N,20,T>=4]')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite temporal branch input')
    midpoint = x.shape[-1] // 2
    features = np.empty((len(x), 420), dtype=np.float32)
    for i, trial in enumerate(x):
        features[i, :210] = log_euclidean_cov_feature(trial[:, :midpoint])
        features[i, 210:] = log_euclidean_cov_feature(trial[:, midpoint:])
    if not np.isfinite(features).all():
        raise FloatingPointError('Non-finite temporal covariance feature')
    return features


def split_indices(y, fraction=0.3, seed=666):
    # Same unstratified sklearn split as the old script, now with saved row indices.
    train, held = train_test_split(np.arange(len(y)), test_size=fraction, random_state=seed)
    if len(train) < 2 or len(held) < 1:
        raise ValueError('Need at least two training trials and one held-out trial')
    if len(np.unique(y[train])) != 3:
        raise ValueError('Training split lacks a class; increase training fraction/change seed')
    return train, held


def ea_reference(x):
    """SPD inverse square root via symmetric eigendecomposition, with checks.

    Same trial covariance estimator as the original code; no regularization or
    eigenvalue clipping is introduced. Invalid numerical results stop training.
    """
    covariance = np.mean(np.stack([np.cov(trial) for trial in x]), axis=0)
    covariance = np.asarray(covariance, dtype=np.float64)
    if not np.isfinite(covariance).all():
        raise FloatingPointError('Non-finite EA covariance')
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise FloatingPointError('EA covariance is not symmetric')
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, vectors = np.linalg.eigh(covariance)
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
        raise ValueError('EA covariance is not positive definite')
    identity = np.eye(covariance.shape[0], dtype=np.float64)
    if not np.allclose(vectors.T @ vectors, identity, rtol=1e-8, atol=1e-8):
        raise FloatingPointError('Invalid EA eigenvectors; inspect NumPy/BLAS environment')
    reference = (vectors * (1.0 / np.sqrt(eigenvalues))[None, :]) @ vectors.T
    if not np.isfinite(reference).all() or not np.allclose(reference, reference.T, rtol=1e-8, atol=1e-10):
        raise FloatingPointError('Invalid or asymmetric EA inverse square root')
    whitened = reference @ covariance @ reference.T
    error = float(np.linalg.norm(whitened - identity, ord='fro') / np.sqrt(len(identity)))
    if not np.isfinite(error) or error > 1e-6:
        raise FloatingPointError(f'EA whitening check failed: relative residual={error:.6g}; inspect numerical libraries')
    return reference


def channel_mapping():
    from utils.channel_list import Your3ClassMI_chn_names, use_channels_names, channel_positions
    actual = Your3ClassMI_chn_names
    if len(actual) != 20 or len(use_channels_names) != 45:
        raise ValueError('This model expects the original 20-to-45 channel template')
    positions = np.asarray([channel_positions[c] for c in actual], dtype=np.float64)
    weights = np.zeros((45, 20), dtype=np.float64)
    for i, name in enumerate(use_channels_names):
        if name in actual:
            weights[i, actual.index(name)] = 1.0
        else:
            distances = np.linalg.norm(positions - channel_positions[name], axis=1)
            row = 1.0 / (distances + 1e-6)
            weights[i] = row / row.sum()
    return weights


def prepare_split(train_x, held_x, mode='independent'):
    if mode not in ('independent', 'train'):
        raise ValueError('Unknown EA mode')
    train_ref = ea_reference(train_x)
    held_ref = ea_reference(held_x) if mode == 'independent' else train_ref
    weights = channel_mapping()
    # Preserve the original intermediate float32 conversion BEFORE interpolation.
    train = (weights @ (train_ref @ train_x).astype(np.float32)).astype(np.float32)
    held = (weights @ (held_ref @ held_x).astype(np.float32)).astype(np.float32)
    if not np.isfinite(train).all() or not np.isfinite(held).all():
        raise FloatingPointError('Non-finite preprocessed EEG')
    return train, held, dict(train_ea=train_ref, heldout_ea=held_ref, channel_mapping=weights)


class SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Keep original BN behaviour except a size-one training tail uses running stats."""
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


class MIRepNetRiemTemporal(nn.Module):
    def __init__(self, emb_size=256, depth=6, pretrain=None, temporal_hidden=128,
                 temporal_dropout=0.3, branch_mode='triple'):
        super().__init__()
        from model.mlm import mlm_mask
        if emb_size % 8 or branch_mode not in ('dual', 'triple'):
            raise ValueError('Invalid embedding size or branch mode')
        self.branch_mode = branch_mode
        self.backbone = mlm_mask(emb_size=emb_size, depth=depth, n_classes=3,
                                 pretrain=None, pretrainmode=False)
        self.pretrain_report = {'path': None, 'loaded_tensors': 0}
        if pretrain is not None:
            self.load_backbone(pretrain)
        # Neither original component contributes to the mean-pooled feature path.
        self.backbone.clshead = nn.Identity()
        self.backbone.embedding.chan_embed.requires_grad_(False)
        self.riem_branch = nn.Sequential(
            nn.Linear(210, 256), SingletonSafeBatchNorm1d(256), nn.ELU(),
            nn.Dropout(0.3), nn.Linear(256, emb_size),
            SingletonSafeBatchNorm1d(emb_size), nn.ELU())
        if branch_mode == 'triple':
            self.temporal_branch = nn.Sequential(
                nn.Linear(420, temporal_hidden), nn.LayerNorm(temporal_hidden),
                nn.ELU(), nn.Dropout(temporal_dropout),
                nn.Linear(temporal_hidden, emb_size))
        branches = 3 if branch_mode == 'triple' else 2
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(branches * emb_size), nn.Dropout(0.5),
            nn.Linear(branches * emb_size, 3))

    def load_backbone(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        for key in ('state_dict', 'model_state_dict', 'model'):
            if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get(key), Mapping):
                checkpoint = checkpoint[key]
                break
        if not isinstance(checkpoint, Mapping):
            raise ValueError('Expected a tensor state-dict checkpoint')
        current = self.backbone.state_dict()
        selected = {}
        for name, value in checkpoint.items():
            if name.startswith('module.'):
                name = name[7:]
            if name.startswith('backbone.'):
                name = name[9:]
            if name.startswith('clshead.'):
                continue
            if name in current and torch.is_tensor(value) and value.shape == current[name].shape:
                selected[name] = value
        required = [k for k in current if k.startswith('transformer.') or
                    (k.startswith('embedding.') and not k.startswith('embedding.chan_embed.'))]
        missing = [k for k in required if k not in selected]
        if missing:
            raise ValueError(f'Incomplete/incompatible pretrained backbone: {missing[:12]}')
        self.backbone.load_state_dict(selected, strict=False)
        self.pretrain_report = dict(path=str(path), loaded_tensors=len(selected),
                                    required_tensors=len(required), missing_required=missing)

    def forward(self, x, riem_feat, temporal_feat=None):
        if x.ndim != 3 or x.shape[1] != 45 or x.shape[2] < 99:
            raise ValueError('Expected EEG [B,45,T>=99]')
        if riem_feat.shape != (x.shape[0], 210):
            raise ValueError('Expected paired global features [B,210]')
        deep, _ = self.backbone(x)
        features = [deep, self.riem_branch(riem_feat)]
        if self.branch_mode == 'triple':
            if temporal_feat is None or temporal_feat.shape != (x.shape[0], 420):
                raise ValueError('Expected paired temporal features [B,420]')
            features.append(self.temporal_branch(temporal_feat))
        fused = torch.cat(features, dim=1)
        return fused, self.fusion_head(fused)


class DiagnosticDual(MIRepNetRiemTemporal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Extra heads must not change shared initialization or subsequent RNG.
        with torch.random.fork_rng(devices=[]):
            width = self.fusion_head[-1].in_features // 2
            self.deep_probe = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
            self.riem_probe = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))


def ogm_coefficients(deep_score, riem_score, alpha):
    # CVPR 2022 Eq.(10), using independent auxiliary heads as adapted scores.
    # Exactly tied scores leave both branches unchanged.
    ratio = deep_score / max(riem_score, 1e-12)
    if ratio > 1:
        return 1.0 - float(np.tanh(alpha * ratio)), 1.0
    if ratio < 1:
        return 1.0, 1.0 - float(np.tanh(alpha / max(ratio, 1e-12)))
    return 1.0, 1.0


def gradient_stats(parameters):
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    if any(not torch.isfinite(g).all() for g in grads):
        raise FloatingPointError('Non-finite branch gradient')
    return sum(g.double().square().sum().item() for g in grads) ** 0.5


def make_loader(x, r, t, y, args, training):
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(r, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.num_workers, drop_last=False)


def run_epoch(model, loader, device, optimizer=None, mode='diagnose',
              aux_weight=0.1, alpha=0.1, active=False):
    training = optimizer is not None
    model.train(training)
    sums = dict(loss=0., acc=0., deep_acc=0., riem_acc=0., deep_score=0.,
                riem_score=0., deep_ce=0., riem_ce=0., deep_k=0., riem_k=0.,
                deep_grad_pre=0., riem_grad_pre=0., deep_grad_post=0., riem_grad_post=0.)
    count = 0
    probabilities, truths = [], []
    deep_params = list(model.backbone.parameters())
    riem_params = list(model.riem_branch.parameters())
    with torch.set_grad_enabled(training):
        for x, r, t, y in loader:
            x, r, t, y = (v.to(device) for v in (x, r, t, y))
            if training:
                optimizer.zero_grad(set_to_none=True)
            fused, logits = model(x, r, t)
            deep, riem = fused.chunk(2, dim=1)
            # Diagnostic probes learn without sending gradients to either encoder.
            if mode == 'diagnose':
                deep, riem = deep.detach(), riem.detach()
            dl, rl = model.deep_probe(deep), model.riem_probe(riem)
            loss = F.cross_entropy(logits, y)
            dc, rc = F.cross_entropy(dl, y), F.cross_entropy(rl, y)
            total = loss + aux_weight * (dc + rc)
            if not torch.isfinite(total):
                raise FloatingPointError('Non-finite loss')
            ds = dl.detach().softmax(1).gather(1, y[:, None]).mean().item()
            rs = rl.detach().softmax(1).gather(1, y[:, None]).mean().item()
            dk, rk = (ogm_coefficients(ds, rs, alpha)
                      if training and mode == 'ogm' and active else (1., 1.))
            dg = rg = dpost = rpost = 0.
            if training:
                total.backward()
                dg, rg = gradient_stats(deep_params), gradient_stats(riem_params)
                for parameters, k in ((deep_params, dk), (riem_params, rk)):
                    for p in parameters:
                        if p.grad is not None:
                            p.grad.mul_(k)
                dpost, rpost = gradient_stats(deep_params), gradient_stats(riem_params)
                optimizer.step()
            n = len(y)
            values = dict(loss=loss.item(), acc=100.*(logits.argmax(1)==y).float().mean().item(),
                deep_acc=100.*(dl.argmax(1)==y).float().mean().item(),
                riem_acc=100.*(rl.argmax(1)==y).float().mean().item(),
                deep_score=ds, riem_score=rs, deep_ce=dc.item(), riem_ce=rc.item(),
                deep_k=dk, riem_k=rk, deep_grad_pre=dg, riem_grad_pre=rg,
                deep_grad_post=dpost, riem_grad_post=rpost)
            for key in sums:
                sums[key] += values[key] * n
            count += n
            if not training:
                probabilities.append(logits.softmax(1).cpu().numpy())
                truths.append(y.cpu().numpy())
    result = {key: value/count for key, value in sums.items()}
    result.update(probabilities=None if training else np.concatenate(probabilities),
                  labels=None if training else np.concatenate(truths))
    return result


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
    data = ThreeBranchData(resolve_path(args.data_dir or Path('data/3ClassMI'), root))
    subjects = args.subjects if args.subjects is not None else data.ids
    if len(set(subjects)) != len(subjects) or not set(subjects).issubset(data.ids):
        raise ValueError('Invalid or duplicate subject IDs')
    pretrain = resolve_path(args.pretrain_path, root)
    if not pretrain.is_file():
        raise FileNotFoundError(pretrain)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    output = resolve_path(args.output_dir or Path('result_3_riem_train80_ogm_5fold_eafix'), root)
    run_dir = output / f'{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_{args.ogm_mode}'
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ('splits', 'preprocessing', 'predictions', 'checkpoints'):
        (run_dir / name).mkdir()
    config = dict(vars(args), device=str(device), folds=5,
                  split='within-subject StratifiedKFold(shuffle=True), sessions pooled',
                  reporting='final epoch; each trial tested exactly once per seed',
                  seed_policy='same initialization seed for every subject and fold; independent fresh models',
                  ea_protocol='batch-transductive' if args.ea_mode == 'independent' else 'train-only',
                  ea_solver='symmetric np.linalg.eigh with orthogonality and whitening checks',
                  actual_subject_ids=subjects, label_values=data.label_values.tolist(),
                  source_sha256=sha256(Path(__file__)), pretrained_sha256=sha256(pretrain),
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  scipy_version=__import__('scipy').__version__,
                  platform=__import__('platform').platform(),
                  cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  model_source_sha256=sha256(root / 'model/mlm.py'),
                  channel_source_sha256=sha256(root / 'utils/channel_list.py'),
                  data_sha256={str(p): sha256(p) for p in data.paths})
    write_json(run_dir / 'config.json', config)
    fold_results, subject_results, predictions, diagnostics, epochs = [], [], [], [], []
    def save_rows(name, rows):
        if rows:
            write_csv(run_dir / name, list(rows[0]), rows)
    with (run_dir / 'train.log').open('w', encoding='utf-8') as log:
        def report(message):
            print(message, flush=True)
            log.write(message + '\n')
            log.flush()
        report(f'Output: {run_dir}; device={device}; mode={args.ogm_mode}; EA={args.ea_mode}')
        try:
            for seed in range(args.seed, args.seed + args.num_exp):
                for sid in subjects:
                    x, riem, y, global_rows = data.subject(sid)
                    if np.bincount(y, minlength=3).min() < 5:
                        raise ValueError('Each class must have at least five trials')
                    seen = np.zeros(len(y), dtype=np.int64)
                    oof = np.full(len(y), -1, dtype=np.int64)
                    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y), 1):
                        set_seed(seed)
                        assert not np.intersect1d(train_idx, test_idx).size
                        seen[test_idx] += 1
                        tag = f'seed{seed}_sub{sid:02d}_fold{fold}'
                        np.savez_compressed(run_dir / 'splits' / f'{tag}.npz',
                            train_local=train_idx, test_local=test_idx,
                            train_global=global_rows[train_idx], test_global=global_rows[test_idx],
                            train_labels=y[train_idx], test_labels=y[test_idx])
                        tx, vx, metadata = prepare_split(x[train_idx], x[test_idx], args.ea_mode)
                        np.savez_compressed(run_dir / 'preprocessing' / f'{tag}.npz', **metadata)
                        empty = np.zeros((len(y), 0), dtype=np.float32)
                        train_loader = make_loader(tx, riem[train_idx], empty[train_idx], y[train_idx], args, True)
                        test_loader = make_loader(vx, riem[test_idx], empty[test_idx], y[test_idx], args, False)
                        model = DiagnosticDual(args.emb_size, args.depth, pretrain,
                            args.temporal_hidden, args.temporal_dropout, 'dual').to(device)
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
                            tr = run_epoch(model, train_loader, device, optimizer, args.ogm_mode,
                                args.aux_weight, args.ogm_alpha, epoch >= args.ogm_start_epoch)
                            te = run_epoch(model, test_loader, device, mode=args.ogm_mode, aux_weight=args.aux_weight)
                            epochs.append(dict(seed=seed, subject_id=sid, fold=fold, epoch=epoch,
                                train_acc=tr['acc'], test_acc=te['acc'], train_loss=tr['loss'], test_loss=te['loss']))
                            for split, metrics in [('train', tr), ('test', te)]:
                                row = dict(seed=seed, subject_id=sid, fold=fold, epoch=epoch, split=split)
                                row.update({k:v for k,v in metrics.items() if k not in ('probabilities', 'labels')})
                                diagnostics.append(row)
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
                                label=int(label), prediction=int(prediction), p0=float(p[0]), p1=float(p[1]), p2=float(p[2])))
                        fold_results.append(dict(seed=seed, subject_id=sid, fold=fold, train_n=len(train_idx),
                            test_n=len(test_idx), final_epoch=args.epochs, test_acc=te['acc'], test_loss=te['loss']))
                        save_rows('fold_results.csv', fold_results)
                        save_rows('oof_predictions.csv', predictions)
                        save_rows('branch_diagnostics.csv', diagnostics)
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
