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

        # 新增：默认不使用黎曼特征
        self.use_riem = False
        self.riem = None

        if self.dataset_name == 'BNCI2014001-4':
            X = np.load('./data/' + 'BNCI2014001' + '/X.npy')
            y = np.load('./data/' + 'BNCI2014001' + '/labels.npy')
        else:
            X = np.load('./data/' + self.dataset_name + '/X.npy')
            y = np.load('./data/' + self.dataset_name + '/labels.npy')
        print("original data shape:", X.shape, "labels shape:", y.shape)
        # if self.dataset_name == 'BNCI2014004':
        #     self.paradigm = 'MI'
        #     self.num_subjects = len(self.args.sub)
        #     self.sample_rate = 250
        #
        #     # Define trial indices for each subject
        #     subject_indices = {
        #         0: np.arange(160) + 400,
        #         1: np.arange(120) + 1120,
        #         2: np.arange(160) + 1800,
        #         3: np.arange(160) + 2540,
        #         4: np.arange(160) + 3280,
        #         5: np.arange(160) + 4000,
        #         6: np.arange(160) + 4720,
        #         7: np.arange(160) + 5480,
        #         8: np.arange(160) + 6200
        #     }
        #
        #     # Collect indices for selected subjects
        #     indices = []
        #     for subject_id in self.args.sub:
        #         indices.append(subject_indices[subject_id])
        #
        #     # Combine and select data
        #     indices = np.concatenate(indices, axis=0)
        #     X = X[indices]
        #     y = y[indices]
        #
        #     # Resample data (keeping first 1000 time points)
        #     X_resampled = X[:, :, :1000]
        #     self.sample_rate = 250  # Note: This is redundant as it was set above
        #     X = X_resampled
        if self.dataset_name == 'BNCI2014004':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            self.sample_rate = 250

            subjects_path = './data/' + self.dataset_name + '/subjects.npy'
            subjects = np.load(subjects_path)

            # args.sub 是 0~8，MOABB subject 是 1~9
            selected_subjects = [s + 1 for s in self.args.sub]

            indices = np.where(np.isin(subjects, selected_subjects))[0]

            X = X[indices]
            y = y[indices]

            # 统一成 1000 time points
            X = X[:, :, :1000]


        elif self.dataset_name == '3ClassMI':
            self.paradigm = 'MI'
            self.sample_rate = 250
            self.ch_num = X.shape[1]

            # Split-wise Riem 模式下，不读取预先生成的 riem_features.npy
            if not getattr(self.args, "splitwise_riem", False):
                riem = np.load('./data/' + self.dataset_name + '/riem_features.npy').astype(np.float32)
                self.use_riem = True
                print("original riem feature shape:", riem.shape)
            else:
                riem = None
                self.use_riem = False
                print("[Split-wise Riem] Do not load precomputed riem_features.npy")

            try:
                subjects = np.load('./data/' + self.dataset_name + '/subjects.npy')
            except FileNotFoundError:
                subjects = np.load('./data/' + self.dataset_name + '/subject.npy')

            selected_subjects = np.atleast_1d(self.args.sub).astype(int)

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
            if not getattr(self.args, "splitwise_riem", False):
                riem = riem[mask]
                print("selected riem feature shape:", riem.shape)
            else:
                print("[Split-wise Riem] selected X only, riem will be generated after split")

            print("selected X shape:", X.shape)


        else:
            self.paradigm = None
            self.num_subjects = None
            self.sample_rate = None
            self.ch_num = None

        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y)
        print("preprocessed data shape:", X.shape, "preprocessed labels shape:", y.shape)

        self.X = X
        self.y = y

        if self.use_riem:
            self.riem = riem

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.y[idx]
        if self.use_riem:
            riem_feat = self.riem[idx]
            return (
                torch.tensor(sample, dtype=torch.float32),
                torch.tensor(riem_feat, dtype=torch.float32),
                torch.tensor(label, dtype=torch.long)
            )

        return torch.tensor(sample, dtype=torch.float32), torch.tensor(label, dtype=torch.long)