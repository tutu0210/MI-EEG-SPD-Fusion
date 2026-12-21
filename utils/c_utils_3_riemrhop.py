"""Per-subject three-branch fine-tuning; only writes into a new run directory."""
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from dataset_3_riemrhop import ThreeBranchData, split_indices, prepare_split
from model.mlm_3_riemrhop import MIRepNetRiemRHOP
from utils.channel_list import Your3ClassMI_chn_names, use_channels_names


from utils.c_utils_3_rhop1 import set_seed, seed_worker, write_csv


def model_from_args(args):
    return MIRepNetRiemRHOP(emb_size=args.emb_size, depth=args.depth, n_classes=3,
                         pretrain=None if args.from_scratch else args.pretrain_path,
                         segments=args.rhop_segments, k1=args.k1, k2=args.k2,
                         fm_iterations=args.fm_iterations, matrix_dtype=args.matrix_dtype,
                         sice_iterations=args.sice_iterations, sqrt_iterations=args.sqrt_iterations,
                         sparsity=args.sparsity, sice_lr=args.sice_lr)


def run_epoch(model, loader, device, optimizer=None, grad_clip=5.0):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    losses, total, correct = 0.0, 0, 0
    truth, predictions, probabilities = [], [], []
    with torch.set_grad_enabled(training):
        for x, riem, y in loader:
            x, riem, y = x.to(device), riem.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            _, logits = model(x, riem)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite cross-entropy loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()
            pred = logits.argmax(1)
            losses += loss.item() * len(y)
            total += len(y)
            correct += (pred == y).sum().item()
            if not training:
                truth.extend(y.cpu().tolist())
                predictions.extend(pred.cpu().tolist())
                probabilities.extend(logits.softmax(1).cpu().tolist())
    if not total:
        raise ValueError("Empty data loader")
    return losses / total, 100.0 * correct / total, truth, predictions, probabilities


def run_experiment(args):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.cpu_threads)
    data = ThreeBranchData(args.data_dir)
    selected = data.ids if args.subjects is None else args.subjects
    if len(set(selected)) != len(selected) or not set(selected).issubset(data.ids):
        raise ValueError(f"Use distinct ACTUAL subject IDs from {data.ids}")
    if not args.from_scratch and not Path(args.pretrain_path).is_file():
        raise FileNotFoundError(args.pretrain_path)
    run_dir = Path(args.output_dir) / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f") + "_3_riemrhop")
    run_dir.mkdir(parents=True, exist_ok=False)
    for folder in ("splits", "predictions", "preprocessing"):
        (run_dir / folder).mkdir()
    if args.save_checkpoints:
        (run_dir / "checkpoints").mkdir()
    logger = logging.getLogger("3_riemrhop")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for old in list(logger.handlers):
        old.close()
        logger.removeHandler(old)
    for handler in (logging.StreamHandler(), logging.FileHandler(run_dir / "train_3_riemrhop.log", encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    configuration = vars(args).copy()
    configuration.update(actual_subject_ids=selected, device_resolved=str(device),
                         original_label_values=data.label_values.tolist(),
                         input_shape=list(data.x.shape),
                         actual_channel_order=Your3ClassMI_chn_names,
                         template_channel_order=use_channels_names,
                         torch_version=str(torch.__version__),
                         architecture="MIRepNet + original Riemannian MLP + RHOP1",
                         fused_dimension=3 * args.emb_size,
                         riem_source="Recomputed per raw 20-channel float32 trial, before EA; original log_euclidean_cov_feature(eps=1e-6, use_sqrt2=True)",
                         evaluation="last epoch, per-subject random trial holdout; no best-epoch selection")
    if not args.from_scratch:
        configuration["pretrain_sha256"] = hashlib.sha256(Path(args.pretrain_path).read_bytes()).hexdigest()
    (run_dir / "config_3_riemrhop.json").write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics, results = [], []
    logger.info("Run directory: %s", run_dir)
    logger.info("Actual subjects: %s; EA mode: %s; independent EA uses heldout unlabeled statistics", selected, args.ea_mode)
    try:
        for seed in range(args.seed, args.seed + args.num_exp):
            for subject_id in selected:
                # Reset for EACH subject, so subset runs are reproducible.
                set_seed(seed)
                x, riem, y, global_indices = data.subject_with_riem(subject_id)
                train_idx, heldout_idx = split_indices(y, args.val_split, seed, args.stratify)
                if len(np.unique(y[train_idx])) != 3:
                    raise ValueError("Training split misses a class; increase data or use --stratify")
                train, heldout, prep = prepare_split(x[train_idx], x[heldout_idx], args.ea_mode)
                tag = f"seed{seed}_sub{subject_id:02d}_3_riemrhop"
                np.savez(run_dir / "splits" / (tag + ".npz"),
                         train_local_indices=train_idx, heldout_local_indices=heldout_idx,
                         train_global_indices=global_indices[train_idx], heldout_global_indices=global_indices[heldout_idx],
                         train_labels=y[train_idx], heldout_labels=y[heldout_idx], subject_id=subject_id)
                np.savez(run_dir / "preprocessing" / (tag + ".npz"), riem_global_indices=global_indices, riem_features=riem, **prep)
                generator = torch.Generator().manual_seed(seed)
                common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
                train_loader = DataLoader(TensorDataset(torch.from_numpy(train), torch.from_numpy(riem[train_idx]), torch.from_numpy(y[train_idx])),
                                          shuffle=True, generator=generator, **common)
                heldout_loader = DataLoader(TensorDataset(torch.from_numpy(heldout), torch.from_numpy(riem[heldout_idx]), torch.from_numpy(y[heldout_idx])),
                                            shuffle=False, generator=torch.Generator().manual_seed(seed), **common)
                model = model_from_args(args).to(device)
                logger.info("Seed %d subject %d: train=%d heldout=%d; checkpoint=%s; RHOP SPD=%d vector=%d",
                            seed, subject_id, len(train_idx), len(heldout_idx), model.pretrain_report,
                            model.rhop.spd_dim, model.rhop.output_dim)
                parameters = [p for p in model.parameters() if p.requires_grad]
                if args.optimizer == "adam":
                    optimizer = torch.optim.Adam(parameters, lr=args.lr, weight_decay=args.weight_decay)
                else:
                    optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
                scheduler = None
                if args.scheduler == "cosine":
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                elif args.scheduler == "step":
                    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
                for epoch in range(1, args.epochs + 1):
                    lr = optimizer.param_groups[0]["lr"]
                    train_loss, train_acc, *_ = run_epoch(model, train_loader, device, optimizer, args.grad_clip)
                    val_loss, val_acc, truth, pred, prob = run_epoch(model, heldout_loader, device)
                    if scheduler is not None:
                        scheduler.step()
                    row = dict(seed=seed, subject_id=subject_id, epoch=epoch, train_loss=train_loss,
                               train_acc_pct=train_acc, heldout_loss=val_loss, heldout_acc_pct=val_acc, lr=lr)
                    metrics.append(row)
                    write_csv(run_dir / "epoch_metrics_3_riemrhop.csv", metrics)
                    logger.info("Seed %d sub %d epoch %d/%d train %.2f%% heldout %.2f%% loss %.4f/%.4f lr %.3g",
                                seed, subject_id, epoch, args.epochs, train_acc, val_acc, train_loss, val_loss, lr)
                cm = np.zeros((3, 3), dtype=np.int64)
                np.add.at(cm, (np.asarray(truth), np.asarray(pred)), 1)
                prediction_rows = [dict(global_index=int(g), label=int(t), prediction=int(p),
                                        prob_0=float(v[0]), prob_1=float(v[1]), prob_2=float(v[2]))
                                   for g, t, p, v in zip(global_indices[heldout_idx], truth, pred, prob)]
                write_csv(run_dir / "predictions" / (tag + ".csv"), prediction_rows)
                np.save(run_dir / "predictions" / (tag.replace("_3_riemrhop", "_confusion_3_riemrhop") + ".npy"), cm)
                results.append(dict(seed=seed, subject_id=subject_id, train_trials=len(train_idx),
                                    heldout_trials=len(heldout_idx), final_epoch=args.epochs,
                                    accuracy_pct=val_acc))
                write_csv(run_dir / "subject_results_3_riemrhop.csv", results)
                if args.save_checkpoints:
                    torch.save(dict(model_state_dict=model.state_dict(), config=configuration,
                                    subject_id=subject_id, seed=seed, epoch=args.epochs),
                               run_dir / "checkpoints" / (tag + ".pth"))
                del model, optimizer, scheduler, train_loader, heldout_loader
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        summary = []
        for sid in selected:
            values = [r["accuracy_pct"] for r in results if r["subject_id"] == sid]
            summary.append(dict(scope="subject_across_seeds", id=sid, mean_accuracy_pct=float(np.mean(values)),
                                std_accuracy_pct=float(np.std(values, ddof=1)) if len(values) > 1 else None, n=len(values)))
        seed_means = []
        for seed in range(args.seed, args.seed + args.num_exp):
            values = [r["accuracy_pct"] for r in results if r["seed"] == seed]
            seed_means.append(float(np.mean(values)))
            summary.append(dict(scope="seed_across_subjects", id=seed, mean_accuracy_pct=seed_means[-1],
                                std_accuracy_pct=float(np.std(values, ddof=1)) if len(values) > 1 else None, n=len(values)))
        summary.append(dict(scope="overall_seed_means", id="all", mean_accuracy_pct=float(np.mean(seed_means)),
                            std_accuracy_pct=float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else None, n=len(seed_means)))
        write_csv(run_dir / "summary_3_riemrhop.csv", summary)
        logger.info("Completed. Mean accuracy %.2f%%. Results: %s", np.mean(seed_means), run_dir)
        return run_dir
    except Exception:
        logger.exception("Run failed; completed metrics and split indices remain in %s", run_dir)
        raise
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
