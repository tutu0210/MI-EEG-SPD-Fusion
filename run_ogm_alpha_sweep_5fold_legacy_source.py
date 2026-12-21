"""Alpha sweep allowing ONLY a recorded legacy main-script checksum difference.

Use when the historical main experiment should be reused despite a different
main-script byte checksum. This does not certify unchanged training logic.
All other baseline checks in run_ogm_alpha_sweep_5fold.py still apply.
"""
import json
from pathlib import Path
import sys
import run_ogm_alpha_sweep_5fold as sweep

# Copy the two exact baseline paths here, or inherit them from the original runner.
BASELINE_RUNS = {
    "Jeong2020": "/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/result_3_riem_train80_ogm_5fold_eafix/2026-10-20_14-42-42_701853_ogm",
    "AlexMI": "/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/result_alexmi2_riem_train80_ogm_5fold_eafix/2026-10-25_10-38-58_183705_ogm",
}
ALLOW_LEGACY_MAIN_SOURCE = True


def main():
    original_audit = sweep.audit_baseline

    def audit_with_legacy_source(run, expected, hashes, labels, subjects, seed, environment=None):
        config = json.loads((run/"config.json").read_text(encoding="utf-8"))
        previous = config.get("source_sha256")
        current = hashes["source_sha256"]
        adjusted = dict(hashes)
        differs = previous != current
        if differs and ALLOW_LEGACY_MAIN_SOURCE:
            if not isinstance(previous,str) or len(previous)!=64:
                raise ValueError("Historical result has no valid source checksum")
            print("[reuse audit] Main-script checksum differs. Legacy-source compatibility "
                  "enabled; source-code equivalence is unverified. All other checks remain active.",
                  flush=True)
            adjusted["source_sha256"] = previous
        rows = original_audit(run,expected,adjusted,labels,subjects,seed,environment)
        return rows

    def audit_and_record(run, expected, hashes, labels, subjects, seed, environment=None):
        rows = audit_with_legacy_source(run,expected,hashes,labels,subjects,seed,environment)
        config = json.loads((run/"config.json").read_text(encoding="utf-8"))
        records.append(dict(
            baseline_run=str(Path(run).resolve()),
            historical_main_sha256=config.get("source_sha256"),
            current_main_sha256=hashes["source_sha256"],
            legacy_source_allowed=ALLOW_LEGACY_MAIN_SOURCE,
            main_source_equivalence_verified=config.get("source_sha256")==hashes["source_sha256"],
            other_baseline_checks="passed",
            note="A different checksum alone cannot establish whether training logic changed."
        ))
        # Save as soon as a baseline passes, including when later training fails.
        parser_output = None
        for index,value in enumerate(sys.argv[1:]):
            if value=="--output_dir":
                parser_output = sys.argv[1:][index+1]
            elif value.startswith("--output_dir="):
                parser_output = value.split("=",1)[1]
        project = Path(__file__).resolve().parent
        for index,value in enumerate(sys.argv[1:]):
            if value=="--project_dir":
                project = Path(sys.argv[1:][index+1])
            elif value.startswith("--project_dir="):
                project = Path(value.split("=",1)[1])
        output = Path(parser_output) if parser_output else project/"result_ogm_alpha_sweep_5fold"
        output.mkdir(parents=True,exist_ok=True)
        sweep.save_json(output/"legacy_baseline_reuse_audit.json",records)
        return rows

    records = []
    for dataset,flag in [("Jeong2020","--jeong_baseline"),("AlexMI","--alex_baseline")]:
        if BASELINE_RUNS[dataset] and not any(
                value==flag or value.startswith(flag+"=") for value in sys.argv[1:]):
            sys.argv.extend([flag,BASELINE_RUNS[dataset]])
    sweep.audit_baseline = audit_and_record
    try:
        sweep.main()
    finally:
        sweep.audit_baseline = original_audit


if __name__=="__main__":
    main()
