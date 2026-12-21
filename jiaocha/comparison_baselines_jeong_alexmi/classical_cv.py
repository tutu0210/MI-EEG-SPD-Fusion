"""Train-only CSP fitting and nested FBCSP feature/SVM selection."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil
import sys
import joblib
import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from deep_cv import find_data, sha256, csv_save, json_save, metrics, METRICS

HERE = Path(__file__).resolve().parent
BANDS = [(8,12),(12,16),(16,20),(20,24),(24,28),(28,30)]


class CSPFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, filter_bank=False, n_components=4, shrinkage=0.01):
        self.filter_bank = filter_bank
        self.n_components = n_components
        self.shrinkage = shrinkage

    def band_signals(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not self.filter_bank:
            return [x]
        return [sosfiltfilt(butter(4, band, btype="bandpass", fs=250, output="sos"),
                           x, axis=-1) for band in BANDS]

    def fit(self, x, y):
        classes = np.unique(y)
        targets = classes[:1] if len(classes)==2 else classes
        self.filters_ = []
        for signal in self.band_signals(x):
            centered = signal - signal.mean(axis=-1, keepdims=True)
            cov = centered @ centered.transpose(0,2,1) / signal.shape[-1]
            traces = np.trace(cov, axis1=1, axis2=2)
            if np.any(traces<=0):
                raise ValueError("Zero-variance trial")
            cov /= traces[:,None,None]
            cov = ((1-self.shrinkage)*cov
                   + self.shrinkage*np.eye(signal.shape[1])[None]/signal.shape[1])
            filters = []
            for target in targets:
                first = cov[y==target].mean(axis=0)
                second = cov[y!=target].mean(axis=0)
                _, vectors = eigh(first, first+second)
                count = min(self.n_components, signal.shape[1])
                indices = list(range(count//2)) + list(range(signal.shape[1]-(count-count//2),signal.shape[1]))
                filters.append(vectors[:,indices].T)
            self.filters_.append(filters)
        return self

    def transform(self, x):
        features = []
        for signal, filters in zip(self.band_signals(x), self.filters_):
            for projection in filters:
                projected = np.einsum("kc,nct->nkt", projection, signal)
                variance = projected.var(axis=-1)
                features.append(np.log(np.maximum(variance/variance.sum(axis=1,keepdims=True),1e-15)))
        return np.concatenate(features, axis=1)


def mutual_information(x, y):
    return mutual_info_classif(x, y, random_state=666)


def make_estimator(method, seed):
    if method == "csp_lda":
        return Pipeline([("csp", CSPFeatures()),
                         ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    pipeline = Pipeline([
        ("csp", CSPFeatures(filter_bank=True)),
        ("select", SelectKBest(mutual_information, k=8)),
        ("scale", StandardScaler()),
        ("svm", SVC(kernel="rbf", gamma="scale", probability=False)),
    ])
    return GridSearchCV(pipeline, {"svm__C":[0.1,1.,10.]},
                        cv=StratifiedKFold(3,shuffle=True,random_state=seed),
                        scoring="accuracy", refit=True, n_jobs=1, error_score="raise")


def run(default_method=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["csp_lda","fbcsp_svm"], default=default_method,
                        required=default_method is None)
    parser.add_argument("--dataset", choices=["both","Jeong2020","AlexMI"], default="both")
    parser.add_argument("--data_root")
    parser.add_argument("--output_root")
    parser.add_argument("--seeds", nargs="+", type=int, default=[666])
    parser.add_argument("--max_subjects", type=int, default=0)
    parser.add_argument("--resume", choices=["auto","off"], default="auto")
    args = parser.parse_args()
    if (args.max_subjects < 0 or len(set(args.seeds))!=len(args.seeds)
            or any(seed<0 or seed>2**32-1 for seed in args.seeds)):
        parser.error("Invalid subject limit or repeated seeds")
    root = find_data(args.data_root)
    for dataset, folder, classes in [("Jeong2020","3ClassMI",3),("AlexMI","AlexMI2",2)]:
        if args.dataset not in ("both",dataset):
            continue
        data = root/folder
        x = np.load(data/"X.npy", mmap_mode="r")
        raw_y = np.load(data/"labels.npy").reshape(-1)
        subjects = np.load(data/"subjects.npy").reshape(-1)
        if (not np.isfinite(raw_y).all() or not np.isfinite(subjects).all()
                or not np.array_equal(subjects,subjects.astype(np.int64))):
            raise ValueError("Labels and subject IDs must be finite; IDs must be integers")
        values,y = np.unique(raw_y, return_inverse=True)
        if x.ndim!=3 or len(x)!=len(y) or len(x)!=len(subjects) or len(values)!=classes:
            raise ValueError("Invalid EEG/label/subject shapes")
        subject_ids = np.unique(subjects)
        if args.max_subjects:
            subject_ids = subject_ids[:args.max_subjects]
        base = (Path(args.output_root) if args.output_root else HERE/("result_"+args.method+"_5fold"))/dataset
        signature = dict(method=args.method, dataset=dataset, seeds=args.seeds, X_shape=list(x.shape),
                         label_values=values.tolist(), numpy=np.__version__, scipy=scipy.__version__,
                         sklearn=sklearn.__version__, python=sys.version,
                         data_sha256={n:sha256(data/n) for n in ("X.npy","labels.npy","subjects.npy")},
                         source_sha256=sha256(Path(__file__)))
        digest = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        sources = sorted(base.glob("*"),reverse=True) if args.resume=="auto" else []
        out = base/(datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")+"_"
                    +("SMOKE" if args.max_subjects else args.method))
        (out/"completed_folds").mkdir(parents=True)
        (out/"checkpoints").mkdir()
        (out/"splits").mkdir()
        json_save(out/"config.json",dict(signature, signature=digest, subjects=subject_ids.tolist()))
        all_predictions, all_folds, subject_rows = [], [], []
        confusions = {}
        with (out/"train.log").open("w",encoding="utf-8") as log:
            def report(message):
                print(message,flush=True)
                log.write(message+"\n")
                log.flush()
            for sid in subject_ids:
                rows = np.flatnonzero(subjects==sid)
                sx,sy = np.asarray(x[rows],dtype=np.float64),y[rows]
                if not np.isfinite(sx).all() or np.bincount(sy,minlength=classes).min()<5:
                    raise ValueError("Invalid subject EEG or insufficient trials per class")
                for seed in args.seeds:
                    oof = np.full(len(sy),-1,dtype=int)
                    for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(sx,sy),1):
                        tag = f"seed{seed}_sub{int(sid):02d}_fold{fold}"
                        record = None
                        for source in sources:
                            marker = source/"completed_folds"/(tag+".json")
                            if not marker.exists():
                                continue
                            try:
                                candidate = json.loads(marker.read_text(encoding="utf-8"))
                                if (candidate["signature"]!=digest or candidate["train"]!=rows[train].tolist()
                                        or candidate["test"]!=rows[test].tolist()):
                                    continue
                                saved = candidate["predictions"]
                                if len(saved)!=len(test) or [r["label"] for r in saved]!=sy[test].tolist():
                                    continue
                                predictions = np.array([r["prediction"] for r in saved])
                                if (np.any(predictions<0) or np.any(predictions>=classes)
                                        or not np.array_equal([r["global_row"] for r in saved],rows[test])):
                                    continue
                                measured = metrics(sy[test],predictions,classes)
                                if any(abs(measured[key]-candidate["fold"][key])>1e-8 for key in METRICS):
                                    continue
                                if not (source/"checkpoints"/(tag+".joblib")).is_file():
                                    continue
                                record = candidate
                                shutil.copy2(source/"checkpoints"/(tag+".joblib"),out/"checkpoints"/(tag+".joblib"))
                                report("[resume] SKIP completed "+tag)
                                break
                            except (OSError,ValueError,KeyError):
                                continue
                        if record is None:
                            estimator = make_estimator(args.method,seed)
                            estimator.fit(sx[train],sy[train])
                            prediction = estimator.predict(sx[test])
                            joblib.dump(estimator,out/"checkpoints"/(tag+".joblib"))
                            result = dict(seed=seed,subject_id=int(sid),fold=fold,train_n=len(train),
                                          test_n=len(test),**metrics(sy[test],prediction,classes))
                            prediction_rows = [
                                dict(seed=seed,subject_id=int(sid),fold=fold,global_row=int(rows[t]),
                                     label=int(sy[t]),prediction=int(prediction[j]))
                                for j,t in enumerate(test)]
                            record = dict(signature=digest,train=rows[train].tolist(),test=rows[test].tolist(),
                                          fold=result,predictions=prediction_rows)
                            report(f"{dataset} {tag} test={result['accuracy_pct']:.2f}%")
                        np.savez_compressed(out/"splits"/(tag+".npz"),train_local=train,test_local=test,
                                            train_global=rows[train],test_global=rows[test],
                                            train_labels=sy[train],test_labels=sy[test])
                        json_save(out/"completed_folds"/(tag+".json"),record)
                        all_folds.append(record["fold"])
                        all_predictions.extend(record["predictions"])
                        oof[test] = [r["prediction"] for r in record["predictions"]]
                        csv_save(out/"fold_results.csv",all_folds)
                        csv_save(out/"oof_predictions.csv",all_predictions)
                    assert np.all(oof>=0)
                    subject_rows.append(dict(seed=seed,subject_id=int(sid),oof_n=len(sy),
                                             **metrics(sy,oof,classes)))
                    confusions[f"{seed}_{int(sid)}"] = confusion_matrix(sy,oof,labels=range(classes)).tolist()
                    csv_save(out/"subject_metrics.csv",subject_rows)
            summary = []
            for seed in args.seeds:
                records = [r for r in subject_rows if r["seed"]==seed]
                row = dict(dataset=dataset,method=args.method,seed=seed,n_subjects=len(records))
                for name in METRICS:
                    scores = np.array([r[name] for r in records])
                    row[name+"_mean"] = float(scores.mean())
                    row[name+"_sd"] = float(scores.std(ddof=1)) if len(scores)>1 else None
                summary.append(row)
            csv_save(out/"summary.csv",summary)
            json_save(out/"confusion_matrices.json",confusions)
            json_save(out/"status.json",dict(status="complete",smoke=bool(args.max_subjects)))
            report("Complete. "+str(out))


def main(default_method=None):
    with threadpool_limits(limits=1):
        run(default_method)


if __name__ == "__main__":
    main()
