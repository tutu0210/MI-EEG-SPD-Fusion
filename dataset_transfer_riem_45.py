import numpy as np
import torch
from sklearn import preprocessing
from torch.utils.data import Dataset


class EEGTransferDataset(Dataset):
    """
    Unified dataset for source training and target adaptation.

    Supported datasets:
        1) 3ClassMI
        2) AlexMI2 / AlexMI

    Expected files:
        ./data/<dataset_name>/X.npy
        ./data/<dataset_name>/labels.npy
        ./data/<dataset_name>/subjects.npy
        ./data/<dataset_name>/riem_features_45.npy

    Expected shapes:

        3ClassMI:
            X.npy                  [N, 20, T]
            labels.npy             [N]
            subjects.npy           [N]
            riem_features_45.npy   [N, 1035]

        AlexMI2:
            X.npy                  [N, 16, T]
            labels.npy             [N]
            subjects.npy           [N]
            riem_features_45.npy   [N, 1035]
    """

    def __init__(self, args=None):
        self.args = args
        self.dataset_name = args.dataset_name
        self.riem_name = getattr(args, "riem_name", "riem_features_45.npy")
        self.source_all_subjects = getattr(args, "source_all_subjects", False)

        data_dir = f"./data/{self.dataset_name}"

        X = np.load(f"{data_dir}/X.npy").astype(np.float32)
        y = np.load(f"{data_dir}/labels.npy")
        subjects = np.load(f"{data_dir}/subjects.npy").astype(int)
        riem = np.load(f"{data_dir}/{self.riem_name}").astype(np.float32)

        print("original data shape:", X.shape, "labels shape:", y.shape)
        print("original subjects shape:", subjects.shape)
        print("riem feature file:", self.riem_name, "riem shape:", riem.shape)

        if len(X) != len(y) or len(X) != len(subjects) or len(X) != len(riem):
            raise ValueError(
                "X, labels, subjects, and riem features must have the same first dimension. "
                f"Got X={len(X)}, y={len(y)}, subjects={len(subjects)}, riem={len(riem)}"
            )

        self.paradigm = "MI"
        self.sample_rate = 250
        self.ch_num = X.shape[1]
        self.use_riem = True

        available_subjects = np.unique(subjects)

        if self.dataset_name == "3ClassMI" and self.source_all_subjects:
            print("Using all 3ClassMI subjects for source training.")
            selected_subjects = available_subjects
        else:
            if not hasattr(self.args, "sub"):
                raise ValueError(
                    "args.sub is required when not using source_all_subjects=True."
                )

            selected_subjects = np.atleast_1d(self.args.sub).astype(int)

            # Existing code usually loops subject = 0,1,...
            # If subjects.npy uses 1-based IDs, convert 0->1, 1->2, ...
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
            subjects = subjects[mask]

        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y).astype(np.int64)

        print("selected subjects:", np.unique(subjects))
        print("selected data shape:", X.shape)
        print("selected labels shape:", y.shape)
        print("selected riem shape:", riem.shape)
        print("selected label counts:", np.bincount(y))

        self.X = X
        self.y = y
        self.riem = riem
        self.subjects = subjects.astype(int)
        self.num_subjects = len(np.unique(subjects))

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
