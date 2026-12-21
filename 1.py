import numpy as np

data_dir = "./data/BNCI2014004"

X = np.load(f"{data_dir}/X.npy")
y = np.load(f"{data_dir}/labels.npy")
subjects = np.load(f"{data_dir}/subjects.npy")
riem = np.load(f"{data_dir}/riem_features.npy")

print("X:", X.shape)
print("labels:", y.shape)
print("subjects:", subjects.shape)
print("riem:", riem.shape)

print("label unique:", np.unique(y, return_counts=True))
print("subject unique:", np.unique(subjects, return_counts=True))
