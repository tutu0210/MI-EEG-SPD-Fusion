"""Launch an existing main experiment with recovery of completed OOF folds."""
import csv
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np


def read_rows(path):
    if not path.exists():
        return []
    integer_keys = {"seed","subject_id","fold","epoch","train_n","test_n","final_epoch",
                    "global_row","label","prediction"}
    with path.open(encoding="utf-8-sig",newline="") as handle:
        result = []
        for row in csv.DictReader(handle):
            for key,value in list(row.items()):
                if key is None:
                    raise ValueError("Malformed CSV")
                if key in integer_keys:
                    row[key] = int(value)
                else:
                    try:
                        row[key] = float(value)
                    except (TypeError,ValueError):
                        pass
            result.append(row)
    return result


def atomic_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,default=str),encoding="utf-8")
    os.replace(temp,path)


def matches(row, seed, sid, fold):
    return int(row["seed"])==seed and int(row["subject_id"])==sid and int(row["fold"])==fold


class FoldRecovery:
    def __init__(self, output, config, destination, report):
        self.destination = destination
        self.report = report
        self.config = json.loads(json.dumps(config,default=str))
        self.sources = []
        (destination/"completed_folds").mkdir(exist_ok=True)
        ignored = {"platform","gpu_name"}
        for folder in sorted(output.glob("*_ogm"),reverse=True):
            if folder == destination:
                continue
            try:
                old = json.loads((folder/"config.json").read_text(encoding="utf-8"))
                if any(old.get(key)!=value for key,value in self.config.items() if key not in ignored):
                    report(f"[resume] incompatible config, skipped {folder.name}")
                    continue
                tables = {name:read_rows(folder/name) for name in
                          ["fold_results.csv","oof_predictions.csv","epochs.csv","branch_diagnostics.csv"]}
                self.sources.append((folder,tables))
            except (OSError,ValueError,TypeError):
                report(f"[resume] unreadable source, skipped {folder.name}")
        report(f"[resume] compatible previous runs: {len(self.sources)}")

    def recover(self, tag, seed, sid, fold, train, test, rows, labels):
        for folder,tables in self.sources:
            try:
                marker = folder/"completed_folds"/(tag+".json")
                if marker.exists():
                    saved = json.loads(marker.read_text(encoding="utf-8"))
                else:
                    saved = {name:[r for r in values if matches(r,seed,sid,fold)]
                             for name,values in tables.items()}
                folds = saved["fold_results.csv"]
                predictions = saved["oof_predictions.csv"]
                epochs = saved["epochs.csv"]
                if len(folds)!=1 or len(predictions)!=len(test):
                    continue
                result = folds[0]
                assert result["final_epoch"]==self.config["epochs"]
                assert result["train_n"]==len(train) and result["test_n"]==len(test)
                assert len(epochs)==self.config["epochs"]
                assert {r["epoch"] for r in epochs}==set(range(1,self.config["epochs"]+1))
                with np.load(folder/"splits"/(tag+".npz"),allow_pickle=False) as split:
                    for key,value in [("train_local",train),("test_local",test),
                                      ("train_global",rows[train]),("test_global",rows[test]),
                                      ("train_labels",labels[train]),("test_labels",labels[test])]:
                        assert np.array_equal(split[key],value)
                by_row = {int(r["global_row"]):r for r in predictions}
                assert len(by_row)==len(test)
                predictions = [by_row[int(index)] for index in rows[test]]
                assert all(matches(r,seed,sid,fold) for r in predictions)
                assert np.array_equal([r["label"] for r in predictions],labels[test])
                classes = len(self.config["label_values"])
                probs = np.array([[r[f"p{c}"] for c in range(classes)] for r in predictions])
                p = np.array([r["prediction"] for r in predictions],dtype=int)
                assert np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all()
                assert np.allclose(probs.sum(1),1,atol=1e-5)
                assert np.array_equal(probs.argmax(1),p)
                assert abs(100*np.mean(p==labels[test])-result["test_acc"])<1e-5
                for name in ("splits","preprocessing"):
                    shutil.copy2(folder/name/(tag+".npz"),self.destination/name/(tag+".npz"))
                checkpoint = folder/"checkpoints"/(tag+".pth")
                if checkpoint.exists():
                    shutil.copy2(checkpoint,self.destination/"checkpoints"/checkpoint.name)
                saved["oof_predictions.csv"] = predictions
                self.report(f"[resume] SKIP completed {tag}; source={folder.name}")
                return saved,p
            except (OSError,ValueError,KeyError,TypeError,AssertionError,EOFError):
                self.report(f"[resume] incomplete/invalid {tag} in {folder.name}; retrying")
        return None

    def commit(self, tag, seed, sid, fold, folds, predictions, epochs, diagnostics):
        tables = {"fold_results.csv":folds,"oof_predictions.csv":predictions,
                  "epochs.csv":epochs,"branch_diagnostics.csv":diagnostics}
        record = {name:[row for row in values if matches(row,seed,sid,fold)]
                  for name,values in tables.items()}
        atomic_json(self.destination/"completed_folds"/(tag+".json"),record)


def run(original, argv):
    spec = importlib.util.spec_from_file_location("lambda_original_experiment",original)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = inspect.getsource(module.main)
    anchor = "        try:\n            for seed in range(args.seed, args.seed + args.num_exp):"
    if source.count(anchor)!=1:
        raise RuntimeError("Unsupported main-script layout; original file has changed")
    source = source.replace(anchor,
        "        recovery = _FoldRecovery(output, config, run_dir, report)\n"+anchor)
    anchor = "                        np.savez_compressed(run_dir / 'splits' / f'{tag}.npz',"
    insert = """                        recovered = recovery.recover(tag, seed, sid, fold, train_idx, test_idx, global_rows, y)
                        if recovered is not None:
                            saved, pred = recovered
                            fold_results.extend(saved['fold_results.csv'])
                            predictions.extend(saved['oof_predictions.csv'])
                            epochs.extend(saved['epochs.csv'])
                            diagnostics.extend(saved['branch_diagnostics.csv'])
                            oof[test_idx] = pred
                            recovery.commit(tag, seed, sid, fold, fold_results, predictions, epochs, diagnostics)
                            for name, values in [('fold_results.csv',fold_results),('oof_predictions.csv',predictions),
                                                 ('epochs.csv',epochs),('branch_diagnostics.csv',diagnostics)]:
                                save_rows(name, values)
                            continue
"""
    if source.count(anchor)!=1:
        raise RuntimeError("Unsupported fold layout")
    source = source.replace(anchor,insert+anchor)
    anchor = "                        save_rows('branch_diagnostics.csv', diagnostics)"
    if source.count(anchor)!=1:
        raise RuntimeError("Unsupported fold completion layout")
    source = source.replace(anchor,anchor+"\n                        recovery.commit(tag, seed, sid, fold, fold_results, predictions, epochs, diagnostics)")
    module.__dict__["_FoldRecovery"] = FoldRecovery
    original_write_csv = module.write_csv

    def atomic_csv(path, fields, rows):
        temp = path.with_suffix(path.suffix+".tmp")
        original_write_csv(temp,fields,rows)
        os.replace(temp,path)

    module.write_csv = atomic_csv
    exec(compile(source,str(original)+" [fold resume]","exec"),module.__dict__)
    return module.main(argv)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2:])
