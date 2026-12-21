import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from utils.channel_list import (
    AlexMI_chn_names,
    use_channels_names,
    channel_positions,
)


def fix_eeg_shape(X, expected_channels=16):
    """
    Convert EEG data to [N, C, T].

    Supported:
    1) [N, C, T], e.g. [320, 16, 751]
    2) [T, C, N], e.g. [1537, 16, 320]
    3) [N, T, C]
    """
    if X.ndim != 3:
        raise ValueError(f"X must be 3D, but got shape {X.shape}")

    # [N, T, C] -> [N, C, T]
    if X.shape[2] == expected_channels:
        return np.transpose(X, (0, 2, 1))

    # middle dim is channel
    if X.shape[1] == expected_channels:
        # [T, C, N] -> [N, C, T]
        if X.shape[0] > X.shape[2]:
            return np.transpose(X, (2, 1, 0))
        # [N, C, T]
        return X

    raise ValueError(
        f"Cannot infer channel dimension from shape {X.shape}. "
        f"Expected one dimension to be {expected_channels}."
    )


def map_to_template_channels(x, target_channels, actual_channels):
    """
    Same channel-template interpolation strategy as MIRepNet downstream code.

    x: [N, C_original, T]
    return: [N, C_template, T]
    """
    N, C, T = x.shape
    num_target = len(target_channels)

    actual_channels = [ch.upper() for ch in actual_channels]
    target_channels = [ch.upper() for ch in target_channels]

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

    mapped = np.zeros((N, num_target, T), dtype=np.float32)

    for i in range(N):
        mapped[i] = W @ x[i]

        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"Mapped {i + 1}/{N} trials")

    return mapped


def log_euclidean_cov_feature(x, eps=1e-6, use_sqrt2=True):
    """
    x: [C, T]
    return: upper triangular vector of log covariance.
    For 45 channels, dim = 45 * 46 // 2 = 1035.
    """
    C, T = x.shape

    # Remove temporal mean channel-wise.
    x = x - x.mean(axis=1, keepdims=True)

    # Covariance.
    cov = x @ x.T / max(T - 1, 1)

    # Numerical regularization.
    trace = np.trace(cov)
    if trace <= 0 or not np.isfinite(trace):
        trace = 1.0

    cov = cov + eps * trace / C * np.eye(C, dtype=np.float32)

    # Trace normalization.
    cov = cov / np.trace(cov)

    # Matrix logarithm by eigendecomposition.
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, eps, None)

    log_cov = eigvecs @ np.diag(np.log(eigvals)) @ eigvecs.T

    idx = np.triu_indices(C)
    feat = log_cov[idx]

    if use_sqrt2:
        off_diag = idx[0] != idx[1]
        feat[off_diag] *= np.sqrt(2.0)

    return feat.astype(np.float32)


def build_riem_features_45(X):
    """
    X: original AlexMI EEG, fixed to [N, 16, T]
    Step:
        [N, 16, T]
        -> channel-template mapping
        -> [N, 45, T]
        -> log-Euclidean covariance feature
        -> [N, 1035]
    """
    X = fix_eeg_shape(X, expected_channels=16).astype(np.float32)

    print("Input EEG shape after fixing:", X.shape)
    print("Actual channels:", AlexMI_chn_names)
    print("Target template channel num:", len(use_channels_names))

    X45 = map_to_template_channels(
        X,
        target_channels=use_channels_names,
        actual_channels=AlexMI_chn_names,
    )

    print("Mapped EEG shape:", X45.shape)

    N, C, T = X45.shape
    feat_dim = C * (C + 1) // 2

    features = np.zeros((N, feat_dim), dtype=np.float32)

    print(f"Output Riemannian feature shape: [{N}, {feat_dim}]")

    for i in range(N):
        features[i] = log_euclidean_cov_feature(X45[i])

        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"Computed Riemannian features {i + 1}/{N} trials")

    return features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/AlexMI2",
        help="Directory containing X.npy, labels.npy, subjects.npy",
    )
    parser.add_argument(
        "--x_name",
        type=str,
        default="X.npy",
    )
    parser.add_argument(
        "--out_name",
        type=str,
        default="riem_features_45.npy",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    x_path = data_dir / args.x_name
    out_path = data_dir / args.out_name

    if not x_path.exists():
        raise FileNotFoundError(f"Cannot find EEG file: {x_path}")

    print("Loading EEG data from:", x_path)
    X = np.load(x_path)

    features = build_riem_features_45(X)

    np.save(out_path, features)

    print("Saved to:", out_path)
    print("Final feature shape:", features.shape)


if __name__ == "__main__":
    main()
