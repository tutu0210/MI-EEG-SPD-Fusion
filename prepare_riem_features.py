import argparse
from pathlib import Path
import numpy as np


def fix_eeg_shape(X, expected_channels=20):
    """
    Convert EEG data to [N, C, T].
    Expected final shape: [num_trials, 20, time_points]
    """
    if X.ndim != 3:
        raise ValueError(f"X must be 3D, but got shape {X.shape}")

    # Already [N, C, T]
    if X.shape[1] == expected_channels:
        return X

    # [N, T, C] -> [N, C, T]
    if X.shape[2] == expected_channels:
        return np.transpose(X, (0, 2, 1))

    # [T, C, N] -> [N, C, T], possible MATLAB style
    if X.shape[1] == expected_channels:
        return np.transpose(X, (2, 1, 0))

    raise ValueError(
        f"Cannot infer channel dimension from shape {X.shape}. "
        f"Expected one dimension to be {expected_channels}."
    )


def log_euclidean_cov_feature(x, eps=1e-6, use_sqrt2=True):
    """
    x: [C, T]
    return: upper triangular vector of log covariance, shape [C*(C+1)//2]
    """
    C, T = x.shape

    # Remove temporal mean for each channel
    x = x - x.mean(axis=1, keepdims=True)

    # Covariance matrix
    cov = x @ x.T / max(T - 1, 1)

    # Regularization for numerical stability
    trace = np.trace(cov)
    if trace <= 0 or not np.isfinite(trace):
        trace = 1.0

    cov = cov + eps * trace / C * np.eye(C)

    # Trace normalization, reduces amplitude scale differences
    cov = cov / np.trace(cov)

    # Symmetric eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, eps, None)

    # Matrix logarithm: log(C) = V log(Lambda) V^T
    log_cov = eigvecs @ np.diag(np.log(eigvals)) @ eigvecs.T

    # Vectorize upper triangular part
    idx = np.triu_indices(C)
    feat = log_cov[idx]

    # Optional: scale off-diagonal elements by sqrt(2)
    # This preserves the Frobenius inner product after vectorization.
    if use_sqrt2:
        off_diag = idx[0] != idx[1]
        feat[off_diag] *= np.sqrt(2.0)

    return feat.astype(np.float32)


def build_riem_features(X, expected_channels=20):
    X = fix_eeg_shape(X, expected_channels=expected_channels)
    N, C, T = X.shape

    feat_dim = C * (C + 1) // 2
    features = np.zeros((N, feat_dim), dtype=np.float32)

    print(f"Input EEG shape: {X.shape}")
    print(f"Output Riemannian feature shape: [{N}, {feat_dim}]")

    for i in range(N):
        features[i] = log_euclidean_cov_feature(X[i])

        if (i + 1) % 1000 == 0 or (i + 1) == N:
            print(f"Processed {i + 1}/{N} trials")

    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/3ClassMI",
        help="Directory containing X.npy, labels.npy, subject_ids.npy"
    )
    parser.add_argument(
        "--x_name",
        type=str,
        default="X.npy",
        help="EEG data filename"
    )
    parser.add_argument(
        "--out_name",
        type=str,
        default="riem_features.npy",
        help="Output Riemannian feature filename"
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=20,
        help="Number of original EEG channels"
    )


    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    x_path = data_dir / args.x_name
    out_path = data_dir / args.out_name

    if not x_path.exists():
        raise FileNotFoundError(f"Cannot find EEG file: {x_path}")

    print(f"Loading EEG data from: {x_path}")
    X = np.load(x_path)

    features = build_riem_features(X, expected_channels=args.channels)

    np.save(out_path, features)
    print(f"Saved Riemannian features to: {out_path}")
    print(f"Final feature shape: {features.shape}")


if __name__ == "__main__":
    main()
