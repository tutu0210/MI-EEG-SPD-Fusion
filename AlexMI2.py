import os
import glob
import numpy as np
import mne
from scipy.io import savemat


# =========================
# 路径按你的截图修改
# =========================
RAW_DIR = "/home/hz/code/lch/Code_MIRepNet/MIRepNet-main/data/AlexMI_raw"
OUT_DIR = "/home/hz/code/lch/Code_MIRepNet/MIRepNet-main/data/AlexMI_mat_rh_feet"

os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# 预处理参数
# =========================
TMIN = 0.0
TMAX = 3.0

# 论文表格里 AlexMI 是 512 Hz。
# 如果你想严格保留原始采样率，就设成 None。
# 如果你的代码固定吃 751 个点，就设成 250。
FS_OUT = None
# FS_OUT = 250

BANDPASS_LOW = 8
BANDPASS_HIGH = 30

# 是否转成微伏。很多 .mat 数据默认用 uV，建议 True。
TO_UV = True

# label 是否从 0 开始。
# False: right_hand=1, feet=2，更像 MATLAB 数据
# True : right_hand=0, feet=1，更适合很多深度学习代码
LABEL_ZERO_BASED = False


def get_events(raw):
    """优先从 stim channel 找事件；如果失败，再从 annotations 找。"""
    stim_picks = mne.pick_types(raw.info, eeg=False, stim=True)

    if len(stim_picks) > 0:
        stim_names = [raw.ch_names[i] for i in stim_picks]
        print("Stim channels:", stim_names)
        events = mne.find_events(
            raw,
            stim_channel=stim_names,
            shortest_event=1,
            verbose=False
        )
        return events

    print("No stim channel found, trying annotations...")
    events, _ = mne.events_from_annotations(raw)
    return events


def convert_one_subject(raw_path):
    basename = os.path.basename(raw_path)
    subject_name = basename.replace(".raw.fif", "").replace(".fif", "")
    print("\n==============================")
    print("Processing:", basename)

    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)

    print("Original fs:", raw.info["sfreq"])
    print("Original channels:", len(raw.ch_names))

    # 只保留 EEG 和 stim
    raw.pick_types(eeg=True, stim=True)

    # 平均参考 / CAR
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # 对 EEG 做 8-30 Hz 滤波
    raw.filter(
        BANDPASS_LOW,
        BANDPASS_HIGH,
        picks="eeg",
        method="fir",
        verbose=False
    )

    # 找事件
    events = get_events(raw)
    print("All event codes/counts:", dict(zip(*np.unique(events[:, 2], return_counts=True))))

    # 只保留 right hand 和 feet
    event_id = {
        "right_hand": 2,
        "feet": 3,
    }

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=TMIN,
        tmax=TMAX,
        baseline=None,
        picks="eeg",
        preload=True,
        reject_by_annotation=False,
        event_repeated="drop",
        verbose=False
    )

    # 如果需要，epoch 后再重采样
    if FS_OUT is not None:
        epochs.resample(FS_OUT, verbose=False)

    # MNE 默认输出: trial × channel × time，单位是 V
    X = epochs.get_data()

    if TO_UV:
        X = X * 1e6

    # 转成常见 .mat 格式: time × channel × trial
    data = np.transpose(X, (2, 1, 0))

    # 原始事件码：2=right_hand, 3=feet
    raw_labels = epochs.events[:, 2]

    if LABEL_ZERO_BASED:
        # right_hand=0, feet=1
        label = np.where(raw_labels == 2, 0, 1)
    else:
        # right_hand=1, feet=2
        label = np.where(raw_labels == 2, 1, 2)

    label = label.reshape(-1, 1)

    ch_names = np.array(epochs.ch_names, dtype=object)

    print("Epoch data shape, trial × channel × time:", X.shape)
    print("MAT data shape, time × channel × trial:", data.shape)
    print("Label counts:", dict(zip(*np.unique(label, return_counts=True))))

    out_path = os.path.join(OUT_DIR, f"{subject_name}_rh_feet.mat")

    savemat(out_path, {
        "data": data,
        "label": label,
        "fs": float(epochs.info["sfreq"]),
        "ch_names": ch_names,
        "class_names": np.array(["right_hand", "feet"], dtype=object),
        "tmin": TMIN,
        "tmax": TMAX,
        "bandpass": np.array([BANDPASS_LOW, BANDPASS_HIGH]),
        "unit": "uV" if TO_UV else "V",
        "label_info": "right_hand=1, feet=2" if not LABEL_ZERO_BASED else "right_hand=0, feet=1",
    })

    print("Saved:", out_path)

    return data, label, epochs.info["sfreq"], ch_names


def main():
    raw_files = sorted(glob.glob(os.path.join(RAW_DIR, "subject*.raw.fif")))

    if len(raw_files) == 0:
        raise FileNotFoundError(f"No subject*.raw.fif found in {RAW_DIR}")

    all_data = []
    all_label = []
    all_subject = []

    fs_final = None
    ch_names_final = None

    for si, raw_path in enumerate(raw_files, start=1):
        data, label, fs, ch_names = convert_one_subject(raw_path)

        all_data.append(data)
        all_label.append(label)
        all_subject.append(np.full((label.shape[0], 1), si))

        fs_final = fs
        ch_names_final = ch_names

    # 合并 8 个被试
    # data_all: time × channel × all_trials
    data_all = np.concatenate(all_data, axis=2)
    label_all = np.concatenate(all_label, axis=0)
    subject_all = np.concatenate(all_subject, axis=0)

    out_all = os.path.join(OUT_DIR, "AlexMI_rh_feet_all_subjects.mat")

    savemat(out_all, {
        "data": data_all,
        "label": label_all,
        "subject": subject_all,
        "fs": float(fs_final),
        "ch_names": ch_names_final,
        "class_names": np.array(["right_hand", "feet"], dtype=object),
        "tmin": TMIN,
        "tmax": TMAX,
        "bandpass": np.array([BANDPASS_LOW, BANDPASS_HIGH]),
        "unit": "uV" if TO_UV else "V",
        "label_info": "right_hand=1, feet=2" if not LABEL_ZERO_BASED else "right_hand=0, feet=1",
    })

    print("\n==============================")
    print("All subjects saved:", out_all)
    print("All data shape:", data_all.shape)
    print("All label shape:", label_all.shape)
    print("All subject shape:", subject_all.shape)
    print("All label counts:", dict(zip(*np.unique(label_all, return_counts=True))))


if __name__ == "__main__":
    main()
