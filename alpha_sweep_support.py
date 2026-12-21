"""Shared metrics and atomic exports for the alpha experiment."""
import csv
import hashlib
import json
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MAIN_FILES = {
    "Jeong2020": ("c_finetune_3_riem_train80_ogm_5fold_eafix.py", "3ClassMI"),
    "AlexMI": ("c_finetune_alexmi2_riem_train80_ogm_5fold_eafix.py", "AlexMI2"),
}
METRICS = ["accuracy_pct", "precision_macro_pct", "recall_macro_pct", "f1_macro_pct"]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(4*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(temporary,path)


def save_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary,path)


def summarize(run, labels, subjects, seed, weight):
    with (run/"oof_predictions.csv").open(encoding="utf-8-sig",newline="") as handle:
        predictions = list(csv.DictReader(handle))
    selected = [row for row in predictions if int(row["seed"])==seed]
    indices = np.array([int(row["global_row"]) for row in selected])
    if len(indices)!=len(labels) or not np.array_equal(np.sort(indices),np.arange(len(labels))):
        raise ValueError(f"{run}: incomplete or duplicate OOF trial coverage")
    truth = np.array([int(row["label"]) for row in selected])
    predicted = np.array([int(row["prediction"]) for row in selected])
    if not np.array_equal(truth,labels[indices]):
        raise ValueError("Saved labels differ from the current dataset")
    rows = []
    for sid in np.unique(subjects):
        positions = np.flatnonzero(subjects[indices]==sid)
        saved = [selected[index] for index in positions]
        if (set(int(row["subject_id"]) for row in saved)!={int(sid)}
                or set(int(row["fold"]) for row in saved)!=set(range(1,6))):
            raise ValueError("Incomplete five-fold subject predictions")
        y,p = truth[positions],predicted[positions]
        classes = np.arange(len(np.unique(labels)))
        if not np.isin(p,classes).all():
            raise ValueError("Invalid predicted class")
        scores = [accuracy_score(y,p),precision_score(y,p,labels=classes,average="macro",zero_division=0),
                  recall_score(y,p,labels=classes,average="macro",zero_division=0),
                  f1_score(y,p,labels=classes,average="macro",zero_division=0)]
        rows.append(dict(aux_weight=weight,seed=seed,subject_id=int(sid),n_trials=len(y),
                         **dict(zip(METRICS,[100*score for score in scores]))))
    return rows
