"""Five-fold alpha sensitivity, lambda fixed at 0.1, with baseline reuse."""
import argparse
import importlib.util
import json
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import scipy
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold
from alpha_sweep_support import digest, save_json, save_csv, summarize, MAIN_FILES, METRICS

HERE = Path(__file__).resolve().parent
ALPHAS = [0, 0.05, 0.1, 0.2, 0.5]
# Exact completed timestamp folders containing config.json and oof_predictions.csv.
# alpha=0.1 is always imported, never automatically retrained.
BASELINE_RUNS = {
    "Jeong2020": "/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/result_3_riem_train80_ogm_5fold_eafix/2026-10-20_14-42-42_701853_ogm",
    "AlexMI": "/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/result_alexmi2_riem_train80_ogm_5fold_eafix/2026-10-25_10-38-58_183705_ogm",
}


def audit_baseline(run, expected, hashes, labels, subjects, seed, environment=None):
    config = json.loads((run/"config.json").read_text(encoding="utf-8"))
    state = json.loads((run/"status.json").read_text(encoding="utf-8"))
    if state.get("status")!="complete":
        raise ValueError(f"{run}: baseline is not complete")
    excluded = {"project_dir","data_dir","output_dir","pretrain_path","device","num_workers",
                "cpu_threads","save_checkpoints","subjects"}
    mismatches = [key for key,value in vars(expected).items()
                  if key not in excluded and config.get(key)!=value]
    if environment is not None:
        for saved_key,current_key in [("torch_version","torch"),("numpy_version","numpy"),
                                      ("scipy_version","scipy"),("cuda_version","cuda"),
                                      ("cudnn_version","cudnn")]:
            if config.get(saved_key)!=environment[current_key]:
                mismatches.append(saved_key)
    for key in ["source_sha256","pretrained_sha256","model_source_sha256","channel_source_sha256"]:
        if config.get(key)!=hashes[key]:
            mismatches.append(key)
    old_data = config.get("data_sha256")
    if not old_data:
        mismatches.append("missing data_sha256 (cannot verify old data)")
    elif sorted(old_data.values())!=sorted(hashes["data_sha256"].values()):
        mismatches.append("data_sha256")
    if mismatches:
        raise ValueError(f"{run}: baseline cannot be verified against this sweep: {mismatches}. "
                         "Use a matching completed lambda=0.1 run, for example from the lambda sweep.")
    rows = summarize(run,labels,subjects,seed,0.1)
    # Confirm all five train/test index sets, not just complete OOF coverage.
    for sid in np.unique(subjects):
        global_rows = np.flatnonzero(subjects==sid)
        y = labels[global_rows]
        for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(y,y),1):
            path = run/"splits"/f"seed{seed}_sub{int(sid):02d}_fold{fold}.npz"
            with np.load(path,allow_pickle=False) as split:
                for key,value in [("train_local",train),("test_local",test),
                                  ("train_global",global_rows[train]),("test_global",global_rows[test]),
                                  ("train_labels",y[train]),("test_labels",y[test])]:
                    if not np.array_equal(split[key],value):
                        raise ValueError(f"Baseline split mismatch: {path}, {key}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir",type=Path,default=HERE)
    parser.add_argument("--dataset",choices=["both","Jeong2020","AlexMI"],default="both")
    parser.add_argument("--jeong_baseline",default=BASELINE_RUNS["Jeong2020"])
    parser.add_argument("--alex_baseline",default=BASELINE_RUNS["AlexMI"])
    parser.add_argument("--output_dir",type=Path)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--seed",type=int,default=666)
    parser.add_argument("--num_workers",type=int,default=4)
    parser.add_argument("--dry_run",action="store_true")
    args = parser.parse_args()
    root = args.project_dir.resolve()
    output = (args.output_dir or root/"result_ogm_alpha_sweep_5fold").resolve()
    common = ["--project_dir",str(root),"--ogm_mode","ogm","--aux_weight","0.1",
              "--ogm_start_epoch","3","--seed",str(args.seed),"--num_exp","1",
              "--epochs","10","--batch_size","8","--lr","0.001","--weight_decay","1e-6",
              "--optimizer","adam","--scheduler","cosine","--val_split","0.2",
              "--ea_mode","independent","--device",args.device,"--num_workers",str(args.num_workers)]
    environment = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                       sklearn=sklearn.__version__,torch=torch.__version__,cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version(),platform=platform.platform())
    plans = []
    # Validate every reuse source before launching any training.
    for dataset,(filename,folder) in MAIN_FILES.items():
        if args.dataset not in ("both",dataset):
            continue
        script = root/filename
        if not script.is_file():
            raise FileNotFoundError(script)
        source = args.jeong_baseline if dataset=="Jeong2020" else args.alex_baseline
        if args.dry_run:
            print(dataset, "alphas =",ALPHAS,"lambda=0.1; reuse alpha=0.1 from:",source or "NOT SET")
            continue
        if not source:
            raise ValueError(f"Fill BASELINE_RUNS['{dataset}'] with an exact completed baseline folder")
        baseline = Path(source).expanduser()
        if not baseline.is_absolute():
            baseline = root/baseline
        spec = importlib.util.spec_from_file_location("original_alpha_main",script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected = module.parse_args(common+["--ogm_alpha","0.1"])
        data = root/"data"/folder
        subject_file = data/"subjects.npy"
        if not subject_file.exists():
            subject_file = data/"subject.npy"
        _,labels = np.unique(np.load(data/"labels.npy").reshape(-1),return_inverse=True)
        subjects = np.load(subject_file).reshape(-1)
        data_hashes = {name:digest(data/name) for name in ["X.npy","labels.npy","riem_features.npy"]}
        data_hashes[subject_file.name] = digest(subject_file)
        hashes = dict(source_sha256=digest(script),pretrained_sha256=digest(root/"weight/MIRepNet.pth"),
                      model_source_sha256=digest(root/"model/mlm.py"),
                      channel_source_sha256=digest(root/"utils/channel_list.py"),
                      prepare_riem_sha256=digest(root/"prepare_riem_features.py"),data_sha256=data_hashes)
        reused = audit_baseline(baseline,expected,hashes,labels,subjects,args.seed,environment)
        plans.append((dataset,script,baseline,labels,subjects,hashes,reused))
    all_summaries = []
    for dataset,script,baseline,labels,subjects,hashes,reused in plans:
        table, subject_table = [], []
        for alpha in ALPHAS:
            if alpha==0.1:
                run,rows = baseline,reused
                print(f"[reuse alpha=0.1] {dataset}: {run}",flush=True)
            else:
                signature = dict(dataset=dataset,ogm_alpha=alpha,aux_weight=0.1,
                                 arguments=common,environment=environment,hashes=hashes,
                                 resume_helper_sha256=digest(HERE/"lambda_fold_resume.py"))
                token = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:12]
                job = output/dataset/("alpha_"+str(alpha).replace(".","p"))/token
                job.mkdir(parents=True,exist_ok=True)
                save_json(job/"sweep_config.json",signature)
                complete = []
                for path in job.glob("*/status.json"):
                    try:
                        if json.loads(path.read_text(encoding="utf-8")).get("status")=="complete":
                            complete.append(path.parent)
                    except (OSError,ValueError):
                        pass
                if len(complete)>1:
                    raise ValueError(f"Multiple complete runs in {job}")
                if not complete:
                    command = [sys.executable,"-u",str(HERE/"lambda_fold_resume.py"),str(script)]
                    command += common+["--ogm_alpha",str(alpha),"--output_dir",str(job)]
                    print(f"[start/resume] {dataset} alpha={alpha}",flush=True)
                    subprocess.run(command,cwd=root,check=True)
                    complete = [p.parent for p in job.glob("*/status.json")
                                if json.loads(p.read_text(encoding="utf-8")).get("status")=="complete"]
                    if len(complete)!=1:
                        raise RuntimeError("No unique complete result after training")
                else:
                    print(f"[skip complete] {dataset} alpha={alpha}",flush=True)
                run = complete[0]
                rows = summarize(run,labels,subjects,args.seed,0.1)
            rows = [dict(row,ogm_alpha=alpha,dataset=dataset) for row in rows]
            subject_table.extend(rows)
            summary = dict(dataset=dataset,ogm_alpha=alpha,aux_weight=0.1,seed=args.seed,
                           n_subjects=len(rows),reused_baseline=alpha==0.1,source_run=str(run))
            for key in METRICS:
                values = np.array([row[key] for row in rows])
                summary[key+"_mean"] = float(values.mean())
                summary[key+"_sd"] = float(values.std(ddof=1)) if len(values)>1 else None
            table.append(summary)
            (output/dataset).mkdir(parents=True,exist_ok=True)
            save_csv(output/dataset/"alpha_subject_metrics.csv",subject_table)
            save_csv(output/dataset/"alpha_summary.csv",table)
            print("[summary]",summary,flush=True)
        all_summaries.extend(table)
    if all_summaries:
        save_csv(output/("alpha_summary_"+args.dataset+".csv"),all_summaries)


if __name__=="__main__":
    main()
