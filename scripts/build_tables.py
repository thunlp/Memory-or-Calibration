#!/usr/bin/env python3
"""Rebuild compact table JSONs from the checked-in per-sample files.

The script is CPU-only.  It does not need model weights and does not write into
the source audit directories.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calibrate.stats.summary import summarize_rows  # noqa: E402

PER = ROOT / "results/per_sample"
TABLES = ROOT / "results/tables"


def load_json(path: Path):
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def from_summary(block: dict, n_key: str = "n") -> dict:
    d = block["decomposition"]
    return {
        "n": d.get("n", d.get("n_samples")),
        # Same shape as calibrate.stats.summary.summarize_rows; a top-level
        # "recent" key would shadow the recent-window length of the cell.
        "nll": {
            "gold": d["nll"]["GoldMemory"],
            "mismatch": d["nll"]["MismatchMemory"],
            "recent": d["nll"]["RecentOnly"],
        },
        "delta_total": d["delta_total"],
        "delta_calib": d["delta_calib"],
        "delta_content": d["delta_content"],
        "share_calib": d.get("share_calib"),
    }


def ac_cells() -> list[dict]:
    summary = load_json(
        TABLES / "public_compressor_audit/autocompressor_llama2_7b/swe_audit_summary.json"
    )
    mapping = {
        "1a_r128": ("AutoCompressor", 2048, 128),
        "1a_r512": ("AutoCompressor", 2048, 512),
        "1b_r128": ("AutoCompressor", 4096, 128),
        "1b_r512": ("AutoCompressor", 4096, 512),
    }
    out = []
    for key, (name, h, r) in mapping.items():
        out.append(
            {
                "compressor": name,
                "history": h,
                "recent": r,
                **from_summary(summary[key]),
                "per_sample": "results/per_sample/public/autocompressor/per_sample.jsonl",
                "selector": {"task": "swe", "setting": key},
                "paper_ref": "Table 1",
            }
        )
    return out


def icae_cells(name: str, subdir: str, per_sample_dir: str) -> list[dict]:
    summary = load_json(TABLES / "public_compressor_audit" / subdir / "summary.json")["swe"]
    mapping = {
        "1a_r128": (2048, 128),
        "1a_r512": (2048, 512),
        "1b_r128": (4096, 128),
        "1b_r512": (4096, 512),
    }
    out = []
    for key, (h, r) in mapping.items():
        out.append(
            {
                "compressor": name,
                "history": h,
                "recent": r,
                **from_summary(summary[key]),
                "per_sample": f"results/per_sample/public/{per_sample_dir}/per_sample.jsonl",
                "selector": {"task": "swe", "setting": key},
                "paper_ref": "Table 1 / Appendix H" if h == 4096 else "Table 1",
            }
        )
    return out


def qformer_cell() -> dict:
    rows = load_jsonl(PER / "qformer/donor_drift/samples.jsonl")
    block = summarize_rows(rows)
    return {
        "compressor": "Q-Former (in-house)",
        "history": 32768,
        "recent": 1024,
        **block,
        "per_sample": "results/per_sample/qformer/donor_drift/samples.jsonl",
        "selector": {"file": "all rows"},
        "paper_ref": "Table 1; Table tab:a-strata",
    }


def beacon_cells() -> list[dict]:
    out = []
    for setting, h, r in (("1a_r128", 2048, 128), ("1a_r512", 2048, 512)):
        rows = load_jsonl(PER / "beacon" / f"per_sample_{setting}.jsonl")
        rows = [row for row in rows if "Gold@8" in row.get("nll", {}) and "Mismatch@8" in row.get("nll", {})]
        block = summarize_rows(rows)
        out.append(
            {
                "compressor": "Activation Beacon (ratio=8)",
                "history": h,
                "recent": r,
                **block,
                "per_sample": f"results/per_sample/beacon/per_sample_{setting}.jsonl",
                "selector": {"file": "all rows", "ratio": 8},
                "paper_ref": "Table 1 supplement; fig_retention data",
            }
        )
    return out


def main() -> None:
    t1 = {
        "paper_ref": "Table 1 and appendix SWE table",
        "protocol": "Recent/Gold/Mismatch with 10k paired bootstrap, seed 42",
        "cells": [qformer_cell(), *ac_cells(), *icae_cells("ICAE pretrained", "icae_mistral_7b", "icae_pretrained"),
                  *icae_cells("ICAE instruct", "icae_mistral_7b_ft", "icae_instruct"), *beacon_cells()],
    }
    (TABLES / "t1_swe.json").write_text(json.dumps(t1, indent=2, sort_keys=True) + "\n")

    raw = load_json(TABLES / "supplements/raw_decomposition/summary.json")
    domain_a = load_json(TABLES / "supplements/domain_spectrum/autocompressor/summary.json")
    domain_i = load_json(TABLES / "supplements/domain_spectrum/icae/summary.json")
    spectrum = load_json(TABLES / "supplements/domain_spectrum/spectrum.json")
    gist = load_json(TABLES / "supplements/gist_raw_reference/summary.json")
    (TABLES / "t2_domain.json").write_text(
        json.dumps(
            {
                "paper_ref": "Tables 2-5 and appendix domain tables",
                "raw_decomposition": raw,
                "domain_spectrum": {"autocompressor": domain_a, "icae": domain_i, "spectrum": spectrum},
                "gist_alpaca_raw": gist,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    retention = load_json(TABLES / "supplements/retention_and_qformer_raw/task1_retention.json")
    gaps = load_json(TABLES / "supplements/retention_and_qformer_raw/task1_retention_gaps.json")
    (TABLES / "t3_retention.json").write_text(
        json.dumps({"paper_ref": "Table tab:retention; fig_retention", "retention": retention, "gaps": gaps}, indent=2, sort_keys=True) + "\n"
    )

    # t4_action.json, t6_step_curves.* and beacon_retention_table.json are
    # written by their own generators (see the manifest below); reproduce.sh
    # rebuilds them and compares bytes.

    manifest = {
        "t1_swe.json": {
            "description": "SWE main table",
            "paper_ref": ["Table 1", "appendix same/cross-repo strata table (tab:a-strata)"],
            "generator": "scripts/build_tables.py",
            "build": "Q-Former and Beacon cells recomputed from per-sample rows; AutoCompressor and ICAE cells "
                     "copied from the audit summaries (examples/decompose_one_cell.py and tests/test_examples.py "
                     "recompute them from the per-sample rows named by each cell)",
            "inputs": ["results/per_sample/qformer/donor_drift/samples.jsonl", "results/per_sample/beacon/",
                       "results/tables/public_compressor_audit/", "results/per_sample/public/"],
        },
        "t2_domain.json": {
            "description": "Raw-text decomposition, six-domain spectrum and Gist Alpaca+ raw reference",
            "paper_ref": ["Tables 2-5", "appendix domain tables"],
            "generator": "scripts/build_tables.py",
            "build": "assembled from the audit summaries; per-sample rows are in the listed per-sample folders",
            "inputs": ["results/tables/supplements/raw_decomposition/", "results/tables/supplements/domain_spectrum/",
                       "results/tables/supplements/gist_raw_reference/", "results/per_sample/raw_decomposition/",
                       "results/per_sample/domain_spectrum/", "results/per_sample/gist_raw_reference/"],
        },
        "t3_retention.json": {
            "description": "Raw-text retention, paired gaps and format bias",
            "paper_ref": ["retention table (tab:retention)", "fig_retention"],
            "generator": "scripts/build_tables.py",
            "build": "assembled from the retention audit summary",
            "inputs": ["results/tables/supplements/retention_and_qformer_raw/", "results/per_sample/raw_decomposition/",
                       "results/per_sample/qformer/retention/"],
        },
        "t4_action.json": {
            "description": "Five action metrics with iid and trajectory-cluster CIs",
            "paper_ref": ["action-level section"],
            "generator": "calibrate/audit/export_behavior_metrics.py",
            "build": "recomputed from per-sample rows",
            "inputs": ["results/per_sample/action_behavior/beacon_1a_r512.jsonl",
                       "results/per_sample/action_behavior/beacon_1a_r128.jsonl",
                       "results/per_sample/action_behavior/autocompressor_1a_r512.jsonl"],
        },
        "t6_step_curves.json": {
            "description": "Q-Former step dynamics on existing checkpoints (also .csv and .md)",
            "paper_ref": ["Q-Former step dynamics (appendix)"],
            "generator": "calibrate/qformer/summarize_step_curves.py",
            "build": "combined from the per-series step curves",
            "inputs": ["results/per_sample/qformer_step_curves/"],
        },
        "beacon_retention_table.json": {
            "description": "Activation Beacon retention, format bias and calibration-share difference",
            "paper_ref": ["fig_retention", "Beacon supplement"],
            "generator": "calibrate/compressors/beacon/retention_table.py --audit-dir <copy of results/per_sample/beacon>",
            "build": "recomputed from per-sample rows",
            "inputs": ["results/per_sample/beacon/"],
        },
    }
    (TABLES / "table_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
