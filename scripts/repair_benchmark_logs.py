"""One-Off Backfill, Sanitization & Outlier Audit Script for ACE-Step 1.5 Benchmark Logs.

Actions performed (after creating `.bak` backups of every modified file):
  1. Backfills `clap_score` (and `clap_peak_vram_mb`) from `experiment_logs.json` into
     `thesis_experiments.json` and `thesis_experiments.csv`, joining strictly on normalized
     file paths (`os.path.normpath(wav_path) == os.path.normpath(output_wav)` — NEVER `run_id`).
  2. Strips leaked model control tokens (`<|...|>`, e.g. `<|audio_code_60311|>`) and normalizes
     whitespace across:
       - `prompt_tags` in `thesis_experiments.{json,csv}`
       - `prompt` in `experiment_logs.{json,csv}`
       - `prompt` entries in the source prompt dataset JSON (e.g. `batch_config_sinta2_pretest.json`)
  3. Populates `outlier_flag` and `outlier_reason` across both JSON and CSV logs where
     `clap_score < 0.40` (noting elevated `spectral_centroid > 3800 Hz`).
  4. Prints a verification summary confirming 0 remaining null `clap_score` entries,
     0 remaining `<|...|>` tokens, and listing all flagged outlier runs for manual inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.benchmark import (
    CLAP_OUTLIER_THRESHOLD,
    VRAM_CEILING_MB,
    detect_acoustic_semantic_outlier,
    sanitize_prompt_text,
)

SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+?\|>")


def _norm_wav_key(path_str: Any) -> str:
    if not path_str:
        return ""
    return os.path.normcase(os.path.normpath(str(path_str).strip()))


def _backup_file(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    bak = path.with_name(path.name + ".bak")
    shutil.copy2(path, bak)
    return bak


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def repair_benchmark_directory(
    benchmark_dir: Path,
    prompt_dataset_path: Optional[Path] = None,
    clap_threshold: float = CLAP_OUTLIER_THRESHOLD,
) -> Dict[str, Any]:
    exp_json_path = benchmark_dir / "experiment_logs.json"
    exp_csv_path = benchmark_dir / "experiment_logs.csv"
    thesis_json_path = benchmark_dir / "thesis_experiments.json"
    thesis_csv_path = benchmark_dir / "thesis_experiments.csv"

    backups_created: List[str] = []
    for p in (exp_json_path, exp_csv_path, thesis_json_path, thesis_csv_path, prompt_dataset_path):
        if p is not None and p.exists():
            bak = _backup_file(p)
            if bak is not None:
                backups_created.append(str(bak))

    # 1. Load & sanitize experiment_logs.json, build normalized wav_path -> CLAP lookup
    exp_records: List[Dict[str, Any]] = []
    clap_by_wav: Dict[str, Dict[str, Any]] = {}
    exp_tokens_stripped = 0

    if exp_json_path.exists():
        exp_records = json.loads(exp_json_path.read_text(encoding="utf-8"))
        for row in exp_records:
            raw_prompt = str(row.get("prompt", "") or "")
            if SPECIAL_TOKEN_RE.search(raw_prompt):
                exp_tokens_stripped += len(SPECIAL_TOKEN_RE.findall(raw_prompt))
            row["prompt"] = sanitize_prompt_text(raw_prompt)

            c_score = row.get("clap_score")
            cent = row.get("spectral_centroid")
            flag, reason = detect_acoustic_semantic_outlier(c_score, cent, clap_threshold=clap_threshold)
            row["outlier_flag"] = flag
            row["outlier_reason"] = reason

            key = _norm_wav_key(row.get("output_wav"))
            if key:
                clap_by_wav[key] = {
                    "clap_score": c_score,
                    "clap_peak_vram_mb": row.get("clap_peak_vram_mb", 0.0),
                }
        _write_json_atomic(exp_json_path, exp_records)

    # Sync experiment_logs.csv as well
    if exp_csv_path.exists() and exp_records:
        with open(exp_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            exp_fields = list(reader.fieldnames or [])
        for col in ("outlier_flag", "outlier_reason"):
            if col not in exp_fields:
                exp_fields.append(col)
        _write_csv_atomic(exp_csv_path, exp_fields, exp_records)

    # 2. Backfill clap_score & sanitize prompt_tags in thesis_experiments.json
    thesis_records: List[Dict[str, Any]] = []
    backfilled_count = 0
    thesis_tokens_stripped = 0

    if thesis_json_path.exists():
        thesis_records = json.loads(thesis_json_path.read_text(encoding="utf-8"))
        for row in thesis_records:
            raw_tags = str(row.get("prompt_tags", "") or "")
            if SPECIAL_TOKEN_RE.search(raw_tags):
                thesis_tokens_stripped += len(SPECIAL_TOKEN_RE.findall(raw_tags))
            row["prompt_tags"] = sanitize_prompt_text(raw_tags)

            key = _norm_wav_key(row.get("wav_path"))
            matched = clap_by_wav.get(key)
            if matched is not None:
                if row.get("clap_score") is None and matched["clap_score"] is not None:
                    backfilled_count += 1
                row["clap_score"] = matched["clap_score"]
                clap_vram = matched.get("clap_peak_vram_mb")
                if clap_vram is not None:
                    row["clap_peak_vram_mb"] = round(float(clap_vram), 2)
                    if row.get("peak_vram_mb") is not None:
                        row["peak_vram_mb"] = round(max(float(row["peak_vram_mb"]), float(clap_vram)), 2)
                        row["within_vram_ceiling"] = bool(float(row["peak_vram_mb"]) <= VRAM_CEILING_MB)
            else:
                row.setdefault("clap_peak_vram_mb", 0.0)

            flag, reason = detect_acoustic_semantic_outlier(
                row.get("clap_score"), row.get("spectral_centroid"), clap_threshold=clap_threshold
            )
            row["outlier_flag"] = flag
            row["outlier_reason"] = reason

        _write_json_atomic(thesis_json_path, thesis_records)

    # Sync thesis_experiments.csv as well
    if thesis_csv_path.exists() and thesis_records:
        with open(thesis_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            th_fields = list(reader.fieldnames or [])
        for col in ("clap_peak_vram_mb", "outlier_flag", "outlier_reason"):
            if col not in th_fields:
                th_fields.append(col)
        _write_csv_atomic(thesis_csv_path, th_fields, thesis_records)

    # 3. Sanitize source prompt dataset JSON (if provided)
    dataset_tokens_stripped = 0
    if prompt_dataset_path is not None and prompt_dataset_path.exists():
        ds_data = json.loads(prompt_dataset_path.read_text(encoding="utf-8"))
        if isinstance(ds_data, list):
            for entry in ds_data:
                if isinstance(entry, dict):
                    for key_name in ("prompt", "prompt_tags"):
                        if key_name in entry and isinstance(entry[key_name], str):
                            raw_val = entry[key_name]
                            if SPECIAL_TOKEN_RE.search(raw_val):
                                dataset_tokens_stripped += len(SPECIAL_TOKEN_RE.findall(raw_val))
                            entry[key_name] = sanitize_prompt_text(raw_val)
            _write_json_atomic(prompt_dataset_path, ds_data)

    # 4. Verification pass (re-read from disk to be 100% certain)
    verified_exp = json.loads(exp_json_path.read_text(encoding="utf-8")) if exp_json_path.exists() else []
    verified_thesis = json.loads(thesis_json_path.read_text(encoding="utf-8")) if thesis_json_path.exists() else []
    verified_ds = (
        json.loads(prompt_dataset_path.read_text(encoding="utf-8"))
        if (prompt_dataset_path is not None and prompt_dataset_path.exists())
        else []
    )

    null_clap_thesis = sum(1 for r in verified_thesis if r.get("clap_score") is None)
    null_clap_exp = sum(1 for r in verified_exp if r.get("clap_score") is None)

    rem_tokens_thesis = sum(len(SPECIAL_TOKEN_RE.findall(str(r.get("prompt_tags", "")))) for r in verified_thesis)
    rem_tokens_exp = sum(len(SPECIAL_TOKEN_RE.findall(str(r.get("prompt", "")))) for r in verified_exp)
    rem_tokens_ds = sum(
        len(SPECIAL_TOKEN_RE.findall(str(e.get("prompt", "")))) + len(SPECIAL_TOKEN_RE.findall(str(e.get("prompt_tags", ""))))
        for e in verified_ds
        if isinstance(e, dict)
    )

    outliers: List[Dict[str, Any]] = []
    for r in verified_thesis:
        c = r.get("clap_score")
        if c is not None and float(c) < clap_threshold:
            outliers.append(
                {
                    "seed": r.get("seed"),
                    "blind_sample_id": r.get("blind_sample_id"),
                    "clap_score": float(c),
                    "spectral_centroid": r.get("spectral_centroid"),
                    "outlier_reason": r.get("outlier_reason"),
                    "wav_path": r.get("wav_path"),
                }
            )

    summary = {
        "benchmark_dir": str(benchmark_dir),
        "backups_created": backups_created,
        "backfilled_clap_entries": backfilled_count,
        "tokens_stripped": {
            "thesis_experiments": thesis_tokens_stripped,
            "experiment_logs": exp_tokens_stripped,
            "prompt_dataset": dataset_tokens_stripped,
        },
        "verification": {
            "thesis_rows": len(verified_thesis),
            "experiment_rows": len(verified_exp),
            "remaining_null_clap_thesis": null_clap_thesis,
            "remaining_null_clap_exp": null_clap_exp,
            "remaining_special_tokens_thesis": rem_tokens_thesis,
            "remaining_special_tokens_exp": rem_tokens_exp,
            "remaining_special_tokens_dataset": rem_tokens_ds,
        },
        "outliers": outliers,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill clap_score via normalized wav_path, sanitize <|...|> tokens, and audit CLAP outliers."
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("outputs") / "Pre-Test buat SINTA 2" / "benchmarks",
        help="Directory containing experiment_logs.json and thesis_experiments.json.",
    )
    parser.add_argument(
        "--prompt-dataset",
        type=Path,
        default=Path("outputs") / "Pre-Test buat SINTA 2" / "batch_config_sinta2_pretest.json",
        help="Optional source prompt dataset JSON to sanitize.",
    )
    parser.add_argument(
        "--clap-threshold",
        type=float,
        default=CLAP_OUTLIER_THRESHOLD,
        help="CLAP score threshold below which runs are flagged as outliers (default: 0.40).",
    )
    args = parser.parse_args()

    summary = repair_benchmark_directory(
        benchmark_dir=args.benchmark_dir,
        prompt_dataset_path=args.prompt_dataset,
        clap_threshold=args.clap_threshold,
    )

    v = summary["verification"]
    print("=" * 84)
    print(f"BENCHMARK LOG REPAIR & AUDIT SUMMARY | dir={summary['benchmark_dir']}")
    print("-" * 84)
    print(f"Backups created (.bak)             : {len(summary['backups_created'])}")
    for b in summary["backups_created"]:
        print(f"  - {b}")
    print(f"Backfilled clap_score entries      : {summary['backfilled_clap_entries']}")
    print(
        f"Leaked <|...|> tokens stripped     : thesis={summary['tokens_stripped']['thesis_experiments']} | "
        f"experiment_logs={summary['tokens_stripped']['experiment_logs']} | "
        f"dataset={summary['tokens_stripped']['prompt_dataset']}"
    )
    print("-" * 84)
    print(
        f"Verification — null clap_score     : thesis={v['remaining_null_clap_thesis']}/{v['thesis_rows']} | "
        f"experiment_logs={v['remaining_null_clap_exp']}/{v['experiment_rows']}"
    )
    print(
        f"Verification — remaining <|...|>   : thesis={v['remaining_special_tokens_thesis']} | "
        f"experiment_logs={v['remaining_special_tokens_exp']} | "
        f"dataset={v['remaining_special_tokens_dataset']}"
    )
    print("-" * 84)
    print(f"Flagged Outliers (clap_score < {args.clap_threshold:.2f}) : {len(summary['outliers'])}")
    for o in summary["outliers"]:
        print(
            f"  [OUTLIER] seed={o['seed']} | id={o['blind_sample_id']} | "
            f"clap={o['clap_score']:.5f} | centroid={o['spectral_centroid']} Hz | "
            f"reason={o['outlier_reason']} | wav={o['wav_path']}"
        )
    print("=" * 84)

    assert v["remaining_null_clap_thesis"] == 0, "Verification failed: null clap_score remains in thesis_experiments.json!"
    assert v["remaining_null_clap_exp"] == 0, "Verification failed: null clap_score remains in experiment_logs.json!"
    assert v["remaining_special_tokens_thesis"] == 0, "Verification failed: <|...|> token remains in thesis_experiments.json!"
    assert v["remaining_special_tokens_exp"] == 0, "Verification failed: <|...|> token remains in experiment_logs.json!"
    assert v["remaining_special_tokens_dataset"] == 0, "Verification failed: <|...|> token remains in prompt dataset!"
    print("[PASS] All backfill, sanitization, and outlier audit assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
