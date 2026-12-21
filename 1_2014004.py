import numpy as np

X = np.load("./data/BNCI2014004/X.npy")
y = np.load("./data/BNCI2014004/labels.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("label unique:", np.unique(y, return_counts=True))
