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
        riem_name = getattr(args, "riem_name", "riem_features_45.npy")
        riem = np.load(f"{data_dir}/{riem_name}").astype(np.float32)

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
        if selected_subjects.min() == 0 and available_subjects.min() == 1:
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
