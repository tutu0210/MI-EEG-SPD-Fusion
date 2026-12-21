import numpy as np
from sklearn import preprocessing
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample

import torch
from mne.filter import resample
from scipy.spatial.distance import cdist
import pandas as pd
from collections import Counter
from utils.channel_list import *


class EEGDataset(Dataset):
    def __init__(self, args=None):
        self.dataset_name = args.dataset_name
        self.args = args

        use_multiband = getattr(self.args, "use_multiband", False)

        # =========================================================
        # 1. 读取数据
        # =========================================================
        if self.dataset_name == 'BNCI2014001-4':
            data_dir = './data/BNCI2014001'
            X = np.load(data_dir + '/X.npy')
            y = np.load(data_dir + '/labels.npy')

        else:
            data_dir = './data/' + self.dataset_name

            # 只有 3ClassMI 多频段实验时，读取 X_bands.npy
            if self.dataset_name == '3ClassMI' and use_multiband:
                X = np.load(data_dir + '/bands/X_bands.npy')   # [N, F, C, T]
            else:
                X = np.load(data_dir + '/bands/X.npy')         # [N, C, T]

            y = np.load(data_dir + '/bands/labels.npy')

        print("original data shape:", X.shape, "labels shape:", y.shape)

        # =========================================================
        # 2. BNCI2014004 原来的逻辑，暂时不动
        # =========================================================
        if self.dataset_name == 'BNCI2014004':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            self.sample_rate = 250

            subject_indices = {
                0: np.arange(160) + 400,
                1: np.arange(120) + 1120,
                2: np.arange(160) + 1800,
                3: np.arange(160) + 2540,
                4: np.arange(160) + 3280,
                5: np.arange(160) + 4000,
                6: np.arange(160) + 4720,
                7: np.arange(160) + 5480,
                8: np.arange(160) + 6200
            }

            indices = []
            for subject_id in self.args.sub:
                indices.append(subject_indices[subject_id])

            indices = np.concatenate(indices, axis=0)
            X = X[indices]
            y = y[indices]

            X = X[:, :, :1000]
            self.sample_rate = 250

        # =========================================================
        # 3. 你的 3ClassMI 逻辑，改成兼容单频段和多频段
        # =========================================================
        elif self.dataset_name == '3ClassMI':
            self.paradigm = 'MI'
            self.sample_rate = 250

            # 单频段: X = [N, C, T]
            # 多频段: X = [N, F, C, T]
            if X.ndim == 3:
                self.ch_num = X.shape[1]
            elif X.ndim == 4:
                self.ch_num = X.shape[2]
            else:
                raise ValueError(f"Unexpected X shape for 3ClassMI: {X.shape}")

            try:
                subjects = np.load('./data/' + self.dataset_name + '/bands/subjects.npy')
            except FileNotFoundError:
                subjects = np.load('./data/' + self.dataset_name + '/bands/subject.npy')

            selected_subjects = np.atleast_1d(self.args.sub).astype(int)

            # 如果 args.sub 是 0-based，就转成 1-based
            if selected_subjects.min() == 0:
                selected_subjects = selected_subjects + 1

            self.num_subjects = len(selected_subjects)

            mask = np.isin(subjects, selected_subjects)

            if not np.any(mask):
                raise ValueError(
                    f"No trials found for subjects {selected_subjects}. "
                    f"Available subjects: {np.unique(subjects)}"
                )

            X = X[mask]
            y = y[mask]

            # 统一截断时间长度
            if X.ndim == 3:
                X = X[:, :, :751]        # [N, C, T]
            elif X.ndim == 4:
                X = X[:, :, :, :751]     # [N, F, C, T]

        else:
            self.paradigm = None
            self.num_subjects = None
            self.sample_rate = None
            self.ch_num = None

        # =========================================================
        # 4. 标签编码
        # =========================================================
        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y)

        print("preprocessed data shape:", X.shape, "preprocessed labels shape:", y.shape)

        self.X = X
        self.y = y


    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.y[idx]
        return torch.tensor(sample, dtype=torch.float32), torch.tensor(label,
                                                                       dtype=torch.long)  # Ensure label is of type long
