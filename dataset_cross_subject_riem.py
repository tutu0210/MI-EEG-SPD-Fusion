import os
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn import preprocessing


class CrossSubjectRiemDataset(Dataset):
    """
    LOSO 跨被试数据集。

    mode:
        source_except_target: 选择除 target_subject 外的所有 subject
        target_subject: 只选择 target_subject

    __getitem__:
        eeg_original: [20, T]
        riem_feat: [210]
        label
    """

    def __init__(
        self,
        dataset_name="3ClassMI",
        data_dir=None,
        riem_name="riem_features_original.npy",
        mode="source_except_target",
        target_subject=None,
    ):
        super().__init__()

        self.dataset_name = dataset_name
        self.data_dir = data_dir or os.path.join("./data", dataset_name)
        self.riem_name = riem_name
        self.mode = mode
        self.target_subject = target_subject

        x_path = os.path.join(self.data_dir, "X.npy")
        y_path = os.path.join(self.data_dir, "labels.npy")
        s_path = os.path.join(self.data_dir, "subjects.npy")
        r_path = os.path.join(self.data_dir, riem_name)

        if not os.path.exists(x_path):
            raise FileNotFoundError(x_path)
        if not os.path.exists(y_path):
            raise FileNotFoundError(y_path)
        if not os.path.exists(s_path):
            raise FileNotFoundError(s_path)
        if not os.path.exists(r_path):
            raise FileNotFoundError(r_path)

        X = np.load(x_path).astype(np.float32)
        y = np.load(y_path)
        subjects = np.load(s_path)
        riem = np.load(r_path).astype(np.float32)

        if X.shape[0] != y.shape[0] or X.shape[0] != subjects.shape[0]:
            raise ValueError(
                f"X/y/subjects 数量不一致: X={X.shape}, y={y.shape}, subjects={subjects.shape}"
            )

        if riem.shape[0] != X.shape[0]:
            raise ValueError(
                f"riem trial 数和 X 不一致: riem={riem.shape}, X={X.shape}"
            )

        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y)

        self.all_subjects = np.unique(subjects)
        self.riem_dim = riem.shape[1]

        if mode == "source_except_target":
            mask = subjects != target_subject
        elif mode == "target_subject":
            mask = subjects == target_subject
        else:
            raise ValueError("mode must be source_except_target or target_subject")

        if not np.any(mask):
            raise ValueError(
                f"No data found. mode={mode}, target_subject={target_subject}, "
                f"available subjects={self.all_subjects}"
            )

        self.X = X[mask]
        self.y = y[mask]
        self.subjects = subjects[mask]
        self.riem = riem[mask]

        print("=" * 80)
        print(f"[Dataset] dataset={dataset_name}")
        print(f"[Dataset] mode={mode}, target_subject={target_subject}")
        print(f"[Dataset] X shape={self.X.shape}")
        print(f"[Dataset] riem shape={self.riem.shape}")
        print(f"[Dataset] subjects={np.unique(self.subjects)}")
        print(f"[Dataset] labels={np.unique(self.y, return_counts=True)}")
        print("=" * 80)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        eeg = self.X[idx]
        riem_feat = self.riem[idx]
        label = self.y[idx]

        return (
            torch.tensor(eeg, dtype=torch.float32),
            torch.tensor(riem_feat, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )
