"""Build editable confusion matrices from the two main experiments' OOF CSVs.

Place in the project root and run directly. Set RUN_DIRS below if more than one
experiment exists. Later edit plot_config.json and run with --redraw OUTPUT_DIR.
Requires numpy and matplotlib; no training or GPU is needed.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

# Exact timestamp run folders containing oof_predictions.csv, not data folders.
RUN_DIRS = {
    "Jeong2020": "/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/result_3_riem_train80_ogm_5fold_eafix/2026-10-20_14-42-42_701853_ogm",
    "AlexMI": "",
}
# For PyCharm redraw without command-line parameters, set this to the exported
# timestamp folder AFTER editing its plot_config.json.
REDRAW_DIR = ""
SPECS = {
    "Jeong2020": (3, 25, 450, ["result_3_riem_train80_ogm_5fold_eafix",
                              "result_3_riem_train80_ogm_5fold"]),
    "AlexMI": (2, 8, 40, ["result_alexmi2_riem_train80_ogm_5fold_eafix",
                         "result_alexmi2_riem_train80_ogm_5fold"]),
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_run(root, dataset, explicit):
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.is_file() and path.name == "oof_predictions.csv":
            path = path.parent
        if not (path / "oof_predictions.csv").is_file():
            raise FileNotFoundError(str(path / "oof_predictions.csv"))
        return path
    candidates = []
    for directory in SPECS[dataset][3]:
        parent = root / directory
        candidates.extend(p.parent for p in parent.glob("*/oof_predictions.csv"))
        if (parent / "oof_predictions.csv").is_file():
            candidates.append(parent)
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        listing = "\n".join(str(p) for p in candidates) or "(none found)"
        raise ValueError(
            f"{dataset}: found {len(candidates)} result folders. Set RUN_DIRS "
            f"at the top of this script, or --jeong_run / --alex_run, to the "
            f"exact timestamp folder. Candidates:\n{listing}"
        )
    return candidates[0]


def load_predictions(run, dataset):
    classes, people, trials, _ = SPECS[dataset]
    path = run / "oof_predictions.csv"
    required = ["seed", "subject_id", "fold", "global_row", "label", "prediction"]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns are {required}")
        values = [[int(row[key]) for key in required] for row in reader]
    a = np.asarray(values, dtype=np.int64)
    if not len(a):
        raise ValueError(f"{path}: empty predictions")
    if np.any(a[:, 4:6] < 0) or np.any(a[:, 4:6] >= classes):
        raise ValueError(f"{path}: expected encoded class IDs 0..{classes-1}")
    if np.any(a[:, 3] < 0):
        raise ValueError("Negative global trial index")
    config = read_json(run / "config.json") if (run / "config.json").exists() else {}
    if (run / "status.json").exists() and read_json(run / "status.json").get("status") != "complete":
        raise ValueError(f"{run}: training status is not complete")
    for seed in np.unique(a[:, 0]):
        group = a[a[:, 0] == seed]
        ids = np.unique(group[:, 1])
        if len(ids) != people:
            raise ValueError(f"{dataset} seed{seed}: expected {people} subjects, got {len(ids)}")
        if len(np.unique(group[:, 3])) != len(group):
            raise ValueError(f"{dataset} seed{seed}: duplicate OOF global_row")
        expected_ids = config.get("actual_subject_ids")
        if expected_ids is not None and set(ids) != set(expected_ids):
            raise ValueError("Subject IDs differ from the training config")
        for sid in ids:
            subject = group[group[:, 1] == sid]
            if len(subject) != trials or set(subject[:, 2]) != set(range(1, 6)):
                raise ValueError(f"{dataset} seed{seed} subject{sid}: incomplete five-fold OOF")
            if any(np.sum(subject[:, 2] == fold) != trials // 5 for fold in range(1, 6)):
                raise ValueError("Wrong test trial count per fold")
            if not np.all(np.bincount(subject[:, 4], minlength=classes) == trials // classes):
                raise ValueError(f"{dataset} subject{sid}: unexpected class support")
    return a, config, hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_rows(matrix):
    support = matrix.sum(axis=-1, keepdims=True)
    return np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support != 0)


def matrix_csv(path, matrix):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class / predicted_class"] + list(range(matrix.shape[-1])))
        for index, row in enumerate(matrix):
            writer.writerow([index] + row.tolist())


def build_dataset(dataset, a, training_config, run, out, plot_config):
    classes = SPECS[dataset][0]
    raw_values = training_config.get("label_values", list(range(classes)))
    # Neutral labels prevent an unverified semantic label order in the figures.
    names = [f"Class {index} (raw {raw_values[index]})" for index in range(classes)]
    for seed in np.unique(a[:, 0]):
        group = a[a[:, 0] == seed]
        ids = np.unique(group[:, 1])
        counts = []
        for sid in ids:
            subject = group[group[:, 1] == sid]
            counts.append(np.bincount(subject[:, 4] * classes + subject[:, 5],
                                      minlength=classes * classes).reshape(classes, classes))
        counts = np.stack(counts)
        subject_normalized = normalize_rows(counts)
        pooled_counts = counts.sum(axis=0)
        pooled_normalized = normalize_rows(pooled_counts)
        subject_mean = subject_normalized.mean(axis=0)
        key = f"{dataset}_seed{seed}"
        folder = out / key
        folder.mkdir()
        np.savez_compressed(folder / "confusion_data.npz",
                            subject_ids=ids, subject_counts=counts,
                            subject_row_normalized=subject_normalized,
                            pooled_counts=pooled_counts,
                            pooled_row_normalized=pooled_normalized,
                            mean_subject_row_normalized=subject_mean,
                            oof_columns=np.array(["seed","subject_id","fold","global_row","label","prediction"]),
                            oof_predictions=group)
        matrix_csv(folder / "pooled_counts.csv", pooled_counts)
        matrix_csv(folder / "pooled_row_percent.csv", pooled_normalized * 100)
        matrix_csv(folder / "mean_subject_row_percent.csv", subject_mean * 100)
        with (folder / "subject_confusion_long.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["subject_id","true_class","predicted_class","count","row_percent"])
            for index, sid in enumerate(ids):
                for true in range(classes):
                    for predicted in range(classes):
                        writer.writerow([sid,true,predicted,counts[index,true,predicted],
                                         subject_normalized[index,true,predicted]*100])
        save_json(folder / "metadata.json", dict(
            dataset=dataset, seed=int(seed), source_run=str(run.resolve()),
            n_subjects=len(ids), n_oof_trials=len(group), raw_label_values=raw_values,
            encoded_class_order=list(range(classes)),
            orientation="rows=true class; columns=predicted class",
            pooling="five OOF test folds merged per subject; average row-normalized matrices across subjects",
            mean_subject_accuracy_pct=float(np.mean([np.trace(m)/m.sum()*100 for m in counts])),
        ))
        plot_config["figures"][key] = dict(
            class_names=names, title=f"{dataset} | Full model | n = {len(ids)}",
            matrix="mean_subject_row_normalized", xlabel="Predicted class", ylabel="True class",
        )


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    config = read_json(out / "plot_config.json")
    style = config["style"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in style["font_candidates"] if name in installed), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": style["font_size"],
                         "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
                         "axes.unicode_minus":False})
    for key, settings in config["figures"].items():
        folder = out / key
        with np.load(folder / "confusion_data.npz", allow_pickle=False) as saved:
            field = settings["matrix"]
            if field not in ("pooled_counts","pooled_row_normalized","mean_subject_row_normalized"):
                raise ValueError("Unsupported matrix choice")
            values = saved[field].copy()
        percentage = field != "pooled_counts"
        if percentage:
            values *= 100
        names = settings["class_names"]
        if len(names) != values.shape[0]:
            raise ValueError(f"{key}: class_names length differs from matrix")
        fig, ax = plt.subplots(figsize=style["figsize"], constrained_layout=True)
        maximum = 100 if percentage else max(1, values.max())
        im = ax.imshow(values, cmap=style["cmap"], vmin=0, vmax=maximum)
        ax.set(xticks=range(len(names)), yticks=range(len(names)),
               xticklabels=names, yticklabels=names,
               xlabel=settings["xlabel"], ylabel=settings["ylabel"], title=settings["title"])
        plt.setp(ax.get_xticklabels(), rotation=style["x_rotation"], ha="center")
        for row in range(len(names)):
            for col in range(len(names)):
                label = (f"{values[row,col]:.{style['decimals']}f}%" if percentage
                         else str(int(values[row,col])))
                ax.text(col, row, label, ha="center", va="center",
                        color="white" if values[row,col] > maximum*0.55 else "black",
                        fontsize=style["annotation_size"])
        if style["colorbar"]:
            fig.colorbar(im, ax=ax, shrink=0.85).set_label(
                style["percent_colorbar_label"] if percentage else style["count_colorbar_label"])
        ax.set_xticks(np.arange(len(names)+1)-0.5, minor=True)
        ax.set_yticks(np.arange(len(names)+1)-0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for extension in ("png","pdf","svg"):
            fig.savefig(folder / f"confusion_matrix.{extension}", dpi=style["dpi"])
        plt.close(fig)
        print("Saved figures:", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=HERE)
    parser.add_argument("--jeong_run")
    parser.add_argument("--alex_run")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--redraw", type=Path, default=Path(REDRAW_DIR) if REDRAW_DIR else None,
                        help="Existing exported output folder with plot_config.json")
    args = parser.parse_args()
    if args.redraw:
        render(args.redraw)
        return
    # Resolve and validate both runs before creating any output.
    inputs = {}
    for dataset, explicit in [("Jeong2020",args.jeong_run),("AlexMI",args.alex_run)]:
        run = resolve_run(args.project_dir, dataset, explicit or RUN_DIRS[dataset])
        predictions, training_config, digest = load_predictions(run, dataset)
        inputs[dataset] = (run, predictions, training_config, digest)
    out = args.output_dir or args.project_dir / "confusion_matrix_exports" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    config = dict(style=dict(font_candidates=["Microsoft YaHei","SimHei","Noto Sans CJK SC",
                                              "WenQuanYi Micro Hei","DejaVu Sans"],
                             font_size=12, annotation_size=13, figsize=[6.5,5.5],
                             cmap="Blues", x_rotation=0, decimals=2, colorbar=True, dpi=400,
                             percent_colorbar_label="Percentage (%)", count_colorbar_label="Trial count"),
                  figures={})
    manifest = {}
    for dataset, (run, a, training_config, digest) in inputs.items():
        build_dataset(dataset, a, training_config, run, out, config)
        manifest[dataset] = dict(source_run=str(run.resolve()), oof_sha256=digest,
                                 seeds=np.unique(a[:,0]).tolist())
    save_json(out / "source_manifest.json", manifest)
    save_json(out / "plot_config.json", config)
    print("Intermediate data saved:", out)
    render(out)


if __name__ == "__main__":
    main()
