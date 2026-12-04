#!/usr/bin/env python3
"""Seven-arm mismatch audit of Activation Beacon (Qwen2-7B-Instruct).

Arms, all scored as mean next-token NLL of the target suffixes Y:

  Recent       NLL(Y | R)              beacon wrapper, ratio 0 (no compression)
  Gold         NLL(Y | M(H),  R)       compressed own history
  Mismatch     NLL(Y | M(H'), R)       compressed donor history
  Full         NLL(Y | H, R)           lossless window over the whole context
  RawRecent    NLL(Y | R)              vanilla LM
  RawGold      NLL(Y | H, R)           vanilla LM
  RawMismatch  NLL(Y | H', R)          vanilla LM

`Recent`/`RawRecent` and `Full`/`RawGold` are the Gate A equivalence pairs, so
they are recomputed inside the audit as well (the gate runs them on 5 windows
first; this script asserts the same tolerance on every scored sample and stops
if it breaks).

Compression: H is exactly one beacon window (2048 tokens, stride 2048), so
ratio r folds it into 2048/r memory slots; R+Y are read raw in the second,
unfinished window.  Two ratios are used (8 and 16 -> 256 / 128 slots).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_beacon import nll_beacon, nll_native  # noqa: E402

GATE_TOL = 1e-5


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    import random

    if not values:
        return {"n": 0, "mean": None}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    mean = sum(values) / n
    return {
        "n": n,
        "mean": mean,
        "ci95": [lo, hi],
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def summarise(rows: list[dict]) -> dict:
    usable = [row for row in rows if all(isinstance(row["nll"].get(name), float) for name in ("Recent", "Gold", "Mismatch", "Full"))]
    if not usable:
        return {"n": 0}
    def col(name):
        return [float(row["nll"][name]) for row in usable]

    recent, gold, mismatch, full = col("Recent"), col("Gold"), col("Mismatch"), col("Full")
    raw_recent, raw_gold = col("RawRecent"), col("RawGold")
    total = [r - g for r, g in zip(recent, gold)]
    calib = [r - m for r, m in zip(recent, mismatch)]
    content = [m - g for m, g in zip(mismatch, gold)]
    raw_total = [r - g for r, g in zip(raw_recent, raw_gold)]
    return {
        "n": len(usable),
        "nll": {
            "Recent": sum(recent) / len(recent),
            "Gold": sum(gold) / len(gold),
            "Mismatch": sum(mismatch) / len(mismatch),
            "Full": sum(full) / len(full),
            "RawRecent": sum(raw_recent) / len(raw_recent),
            "RawGold": sum(raw_gold) / len(raw_gold),
        },
        "delta_total": bootstrap_ci(total),
        "delta_calib": bootstrap_ci(calib),
        "delta_content": bootstrap_ci(content),
        "delta_raw_total": bootstrap_ci(raw_total),
        "memory_gain_vs_recent": bootstrap_ci([r - g for r, g in zip(recent, gold)]),
        "equiv": {
            "max_abs_recent_gap": max(abs(float(row["gaps"]["Recent_vs_RawRecent"])) for row in usable),
            "max_abs_full_gap": max(abs(float(row["gaps"]["Full_vs_RawGold"])) for row in usable),
        },
        # Paired difference, not a ratio: per-sample ratios explode when the
        # sample's (Recent - Full) denominator is near zero.
        "gold_minus_full": bootstrap_ci([g - f for g, f in zip(gold, full)]),
        "mismatch_minus_full": bootstrap_ci([m - f for m, f in zip(mismatch, full)]),
    }


def cpu_tests() -> None:
    # Label alignment: exactly T valid target labels for both conventions.
    for ctx, tgt in ((512, 256), (2048, 256), (0, 13)):
        length = ctx + tgt
        labels_beacon = torch.full((1, length), -100)
        if tgt:
            labels_beacon[0, ctx:] = torch.arange(tgt)
            shifted = torch.cat([labels_beacon[:, 1:], torch.full((1, 1), -100, dtype=labels_beacon.dtype)], dim=1)
            valid = int((shifted != -100).sum())
            if ctx > 0 and valid != tgt:
                raise RuntimeError(f"beacon labels: ctx={ctx} valid={valid} expected {tgt}")
        labels_native = torch.full((1, length), -100)
        if ctx > 0 and tgt:
            labels_native[0, ctx - 1 : ctx + tgt - 1] = torch.arange(tgt)
            if int((labels_native != -100).sum()) != tgt:
                raise RuntimeError("native labels misaligned")
    print(json.dumps({"event": "cpu_tests", "status": "passed"}), flush=True)


_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=f"{MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct")
    parser.add_argument("--windows-dir", type=Path, default=Path(__file__).resolve().parent.parent / "windows")
    parser.add_argument("--settings", default="1a_r512,1a_r128,s1_r512")
    parser.add_argument("--ratios", default="8,16")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "audit_20261125",
    )
    # float32 by default: in bf16 the native and beacon attention paths differ by
    # ~3e-2 / ~7e-2 on NLL, which breaks the per-sample Raw equivalence that the
    # whole arm construction rests on.  fp32 makes the check exact (0.0).
    parser.add_argument("--dtype", default="float32", choices=("bfloat16", "float32"))
    parser.add_argument("--cpu-tests-only", action="store_true")
    args = parser.parse_args()
    cpu_tests()
    if args.cpu_tests_only:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.to("cuda").eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ratios = [int(item) for item in args.ratios.split(",") if item]
    run_config = {
        "model_dir": args.model_dir,
        "settings": args.settings,
        "ratios": ratios,
        "dtype": args.dtype,
        "limit": args.limit,
        "beacon": {key: getattr(model.config, key) for key in ("beacon_window", "beacon_stride", "beacon_pos", "beacon_attn")},
        "arms": ["Recent", "Gold", "Mismatch", "Full", "RawRecent", "RawGold", "RawMismatch"],
        "torch": torch.__version__,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(args.out_dir / "run_config.json", run_config)

    summary: dict = {}
    for setting in [item for item in args.settings.split(",") if item]:
        path = args.windows_dir / f"beacon_windows_{setting}.pt"
        if not path.is_file():
            print(json.dumps({"event": "missing_windows", "setting": setting, "path": str(path)}), flush=True)
            continue
        windows = torch.load(path, weights_only=False)
        if args.limit:
            windows = windows[: args.limit]
        row_path = args.out_dir / f"per_sample_{setting}.jsonl"
        done = {str(row["sample_id"]) for row in read_jsonl(row_path)}
        started = time.time()
        for index, window in enumerate(windows):
            sample_id = str(window["sample_id"])
            if sample_id in done:
                continue
            h, r, y = window["h"].cuda(), window["r"].cuda(), window["y"].cuda()
            donor_h = window.get("donor_h")
            donor_h = None if donor_h is None else donor_h.cuda()
            raw_recent, _ = nll_native(model, r, y)
            recent, _, _ = nll_beacon(model, r, y, ratio=0, window=int(r.numel()) + int(y.numel()), stride=int(r.numel()) + int(y.numel()))
            raw_gold, _ = nll_native(model, torch.cat([h, r]), y)
            total_len = int(h.numel() + r.numel() + y.numel())
            full, _, _ = nll_beacon(model, torch.cat([h, r]), y, ratio=0, window=total_len, stride=total_len)
            raw_mismatch = None
            if donor_h is not None:
                raw_mismatch, _ = nll_native(model, torch.cat([donor_h, r]), y)
            nll: dict[str, float | None] = {
                "Recent": recent,
                "Full": full,
                "RawRecent": raw_recent,
                "RawGold": raw_gold,
                "RawMismatch": raw_mismatch,
            }
            sizes: dict[str, list] = {}
            for ratio in ratios:
                gold, _, sizes_gold = nll_beacon(model, h, torch.cat([r, y]), ratio=ratio, window=2048, stride=2048)
                nll[f"Gold@{ratio}"] = gold
                sizes[f"gold@{ratio}"] = sizes_gold
                if donor_h is not None:
                    mismatch, _, sizes_mis = nll_beacon(model, donor_h, torch.cat([r, y]), ratio=ratio, window=2048, stride=2048)
                    nll[f"Mismatch@{ratio}"] = mismatch
                    sizes[f"mismatch@{ratio}"] = sizes_mis
            # Primary arms reported by the summary use the first ratio.
            primary = ratios[0]
            nll["Gold"] = nll[f"Gold@{primary}"]
            nll["Mismatch"] = nll[f"Mismatch@{primary}"] if donor_h is not None else None
            gaps = {
                "Recent_vs_RawRecent": recent - raw_recent,
                "Full_vs_RawGold": full - raw_gold,
                "Gold_vs_RawGold": (nll["Gold"] - raw_gold) if nll["Gold"] is not None else None,
            }
            record = {
                "task": "swe" if setting.startswith("1a") else "prose",
                "setting": setting,
                "sample_id": sample_id,
                "group_id": window.get("group_id"),
                "donor_sample_id": window.get("donor_sample_id"),
                "lengths": {
                    "h": int(h.numel()),
                    "r": int(r.numel()),
                    "y": int(y.numel()),
                    "donor_h": None if donor_h is None else int(donor_h.numel()),
                },
                "nll": nll,
                "gaps": gaps,
                "beacon_sizes": sizes,
            }
            append_jsonl(row_path, record)
            done.add(sample_id)
            if index % 10 == 0:
                print(json.dumps({"event": "score", "setting": setting, "done": len(done), "n": len(windows),
                                  "elapsed_s": round(time.time() - started, 1),
                                  "recent": recent, "gold": nll["Gold"], "mismatch": nll["Mismatch"]}), flush=True)
            torch.cuda.empty_cache()
        rows = read_jsonl(row_path)
        recent_gap = max(abs(float(row["gaps"]["Recent_vs_RawRecent"])) for row in rows)
        full_gap = max(abs(float(row["gaps"]["Full_vs_RawGold"])) for row in rows)
        if recent_gap > GATE_TOL or full_gap > GATE_TOL:
            write_json(
                args.out_dir / "audit_failure.json",
                {"setting": setting, "recent_gap": recent_gap, "full_gap": full_gap, "tolerance": GATE_TOL,
                 "diagnosis": "Raw equivalence broke during the audit; numbers are not reportable."},
            )
            raise SystemExit(f"equivalence broke on {setting}: recent {recent_gap:.3e} full {full_gap:.3e}")
        per_ratio = {}
        for ratio in ratios:
            subset = [dict(row, nll={**row["nll"], "Gold": row["nll"].get(f"Gold@{ratio}"),
                                    "Mismatch": row["nll"].get(f"Mismatch@{ratio}")}) for row in rows]
            per_ratio[str(ratio)] = summarise(subset)
        summary[setting] = {"n": len(rows), "per_ratio": per_ratio, "recent_gap": recent_gap, "full_gap": full_gap,
                            "elapsed_s": round(time.time() - started, 1)}
        write_json(args.out_dir / f"summary_{setting}.json", summary[setting])
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
