#!/usr/bin/env python3
"""Domain-spectrum check for calibration share.

Inference only. Three added domains, plus the published SWE / prose /
LoCoMo cells:

  repo   CodeSearchNet Python, functions concatenated inside a repository
  calls  Hermes single-turn function calling, packed in dataset order
  gsm    GSM8K question plus the dataset's own step-by-step solution

The structure axis is compressor-independent. A frozen
Mistral-7B-Instruct-v0.2 (no LoRA, no chat template) scores each target
twice: after a single BOS token, and after the mismatch partner's raw
2048-token history. Redundancy is the drop in NLL. The partner is the
same ring walk used by the mismatch audit.

AutoCompressor and pretrained ICAE are scored only on the three new
domains, at H=2048 and R=512. Published cells supply the other three.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from itertools import permutations
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import (  # noqa: E402
    COMPACT_PATH,
    LOCOMO_PATH,
    LOCOMO_VAL_IDS,
    MODEL_DIR,
    SOURCE_DIR,
    SWE_CACHE,
    Auditor,
    choose_partner,
    decompose,
    even_segments,
    load_compact_dev_text,
    load_locomo_validation,
    load_model,
    load_swe_val,
    make_swe_windows,
    round_robin_spans,
    score_windows,
    target_logit_bounds,
)
from audit_public_icae import (  # noqa: E402
    BASE_DIR,
    continuation_windows,
    load_runtime,
    score as score_icae,
)
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
OUT_DIR = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/domain_spectrum")
RAW_DIR = OUT_DIR / "raw"
DOC_DIR = OUT_DIR / "docs"
PUBLISHED = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit")
ICAE_CKPT = Path(f"{MOC_ROOT}/compressors/icae/mistral_7b_pretrained_icae.safetensors")
MISTRAL_SWE_CACHE = PUBLISHED / "icae_mistral_7b" / "swe_val_mistral_tokens.pt"

HISTORY = 2048
RECENT = 512
TARGET = 256
NEED = HISTORY + RECENT + TARGET
LIMIT = 200
SHARD_CHARS = 16000

NEW_DOMAINS = ("repo", "calls", "gsm")
REFERENCE = ("swe", "prose", "locomo")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def pack_texts(pieces: list[str], target_chars: int) -> list[str]:
    docs: list[str] = []
    buf: list[str] = []
    size = 0
    for text in pieces:
        extra = len(text) + (2 if buf else 0)
        if buf and size + extra > target_chars:
            docs.append("\n\n".join(buf))
            buf, size = [], 0
            extra = len(text)
        buf.append(text)
        size += extra
    if buf:
        docs.append("\n\n".join(buf))
    return docs


def write_docs(domain: str, rows: list[dict[str, str]]) -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    path = DOC_DIR / f"{domain}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    chars = [len(row["text"]) for row in rows]
    print(
        json.dumps(
            {
                "event": "docs",
                "domain": domain,
                "n": len(rows),
                "chars_min": min(chars) if chars else 0,
                "chars_median": sorted(chars)[len(chars) // 2] if chars else 0,
            }
        ),
        flush=True,
    )


def prepare_gsm() -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(RAW_DIR / "gsm8k_train.parquet", columns=["question", "answer"])
    pieces = []
    for question, answer in zip(table.column("question").to_pylist(), table.column("answer").to_pylist()):
        if not isinstance(question, str) or not isinstance(answer, str):
            continue
        pieces.append(f"Question: {question.strip()}\n{answer.strip()}")
    shards = pack_texts(pieces, SHARD_CHARS)
    write_docs("gsm", [{"doc_id": f"gsm8k-{index:04d}", "text": text} for index, text in enumerate(shards)])


def prepare_calls() -> None:
    rows = json.loads((RAW_DIR / "hermes_func_calling.json").read_text(encoding="utf-8"))
    pieces = []
    for row in rows:
        turns = []
        for turn in row.get("conversations") or []:
            role = str(turn.get("from") or "")
            value = turn.get("value")
            if not isinstance(value, str) or not value.strip():
                continue
            turns.append(f"{role}: {value.strip()}")
        if turns:
            pieces.append("\n".join(turns))
    shards = pack_texts(pieces, SHARD_CHARS)
    write_docs("calls", [{"doc_id": f"hermes-{index:04d}", "text": text} for index, text in enumerate(shards)])


def prepare_repo() -> None:
    import pyarrow.parquet as pq

    path = RAW_DIR / "code_search_net_python_train.parquet"
    schema = pq.ParquetFile(path).schema_arrow
    names = set(schema.names)
    repo_key = next(key for key in ("repository_name", "repo", "repo_name") if key in names)
    path_key = next(
        key for key in ("func_path_in_repository", "path", "func_path") if key in names
    )
    name_key = "func_name" if "func_name" in names else None
    code_key = next(key for key in ("whole_func_string", "func_code_string", "code") if key in names)
    buckets: dict[str, list[tuple[str, str, str]]] = {}
    columns = [repo_key, path_key, code_key] + ([name_key] if name_key else [])
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
        repos = batch.column(columns.index(repo_key)).to_pylist()
        paths = batch.column(columns.index(path_key)).to_pylist()
        codes = batch.column(columns.index(code_key)).to_pylist()
        funcs = batch.column(columns.index(name_key)).to_pylist() if name_key else [""] * len(repos)
        for repo, func_path, code, func in zip(repos, paths, codes, funcs):
            if not isinstance(repo, str) or not isinstance(code, str) or not code.strip():
                continue
            buckets.setdefault(repo, []).append((str(func_path or ""), str(func or ""), code.strip()))
    ranked = []
    for repo, funcs in buckets.items():
        funcs.sort()
        seen: set[str] = set()
        blocks = []
        for func_path, func, code in funcs:
            digest = hashlib.sha256(code.encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            blocks.append(f"# {func_path}::{func}\n{code}" if func_path or func else code)
        text = "\n\n".join(blocks)
        if len(text) >= 20000:
            ranked.append((hashlib.sha256(repo.encode()).hexdigest(), repo, text[:80000]))
    ranked.sort()
    chosen = ranked[:120]
    write_docs("repo", [{"doc_id": repo, "text": text} for _digest, repo, text in chosen])


def prepare() -> None:
    prepare_gsm()
    prepare_calls()
    prepare_repo()


def load_saved_docs(domain: str) -> list[dict[str, str]]:
    rows = []
    with (DOC_DIR / f"{domain}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) < 2:
        raise RuntimeError(f"{domain} has {len(rows)} documents")
    return rows


def mistral_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR, use_fast=False, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer


def llama_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer


def windows_from_docs(docs: list[dict[str, str]], tokenizer) -> list[dict[str, Any]]:
    encoded = []
    for row in docs:
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=False, return_tensors="pt").input_ids[0]
        encoded.append((row["doc_id"], ids))
    pairs = round_robin_spans(encoded, NEED, NEED, LIMIT)
    windows = []
    for ordinal, (doc_id, span) in enumerate(pairs):
        windows.append(
            {
                "id": f"{doc_id}#w{ordinal:04d}",
                "group_id": doc_id,
                "h": span[:HISTORY].contiguous(),
                "r": span[HISTORY : HISTORY + RECENT].contiguous(),
                "y": span[HISTORY + RECENT :].contiguous(),
                "n_segments": 1,
                "segments": even_segments(HISTORY, 1),
            }
        )
    if len({item["group_id"] for item in windows}) < 2:
        raise RuntimeError("windows come from a single document")
    return windows


def reference_windows(tokenizer) -> dict[str, list[dict[str, Any]]]:
    swe_rows = load_swe_val(SWE_CACHE, None, tokenizer, MISTRAL_SWE_CACHE)
    swe = make_swe_windows(swe_rows, HISTORY, RECENT, TARGET, 1)
    prose_docs = load_compact_dev_text(COMPACT_PATH, tokenizer, 40)
    prose = continuation_windows(prose_docs, HISTORY, RECENT, TARGET, LIMIT)
    dialogues, _questions = load_locomo_validation(LOCOMO_PATH, LOCOMO_VAL_IDS, tokenizer)
    locomo = continuation_windows(dialogues, HISTORY, RECENT, TARGET, 10_000)
    found = {"swe": len(swe), "prose": len(prose), "locomo": len(locomo)}
    expected = {"swe": 197, "prose": 198, "locomo": 15}
    if found != expected:
        raise RuntimeError(f"reference windows {found} != published ICAE counts {expected}")
    return {"swe": swe, "prose": prose, "locomo": locomo}


def release(*objects: Any) -> None:
    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def causal_nll(model, prefix: torch.Tensor, target: torch.Tensor, device: torch.device) -> float:
    ids = torch.cat([prefix.view(1, -1), target.view(1, -1)], dim=1).to(device)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits
    start, end = target_logit_bounds(int(prefix.numel()), int(target.numel()))
    taken = logits[:, start:end, :]
    if int(taken.size(1)) != int(target.numel()):
        raise RuntimeError("target slice length mismatch")
    loss = F.cross_entropy(
        taken.float().reshape(-1, taken.size(-1)),
        target.view(1, -1).to(device).reshape(-1),
        reduction="mean",
    )
    return float(loss.detach())


def redundancy_finished(out_dir: Path) -> bool:
    path = out_dir / "redundancy" / "summary.json"
    if not path.is_file():
        return False
    blob = json.loads(path.read_text(encoding="utf-8"))
    return all(domain in blob for domain in REFERENCE + NEW_DOMAINS)


def score_redundancy(out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM

    if redundancy_finished(out_dir):
        print(json.dumps({"event": "skip", "stage": "redundancy"}), flush=True)
        return
    tokenizer = mistral_tokenizer()
    windows = reference_windows(tokenizer)
    for domain in NEW_DOMAINS:
        windows[domain] = windows_from_docs(load_saved_docs(domain), tokenizer)
        print(json.dumps({"event": "windows", "domain": domain, "n": len(windows[domain]), "groups": len({w['group_id'] for w in windows[domain]})}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    device = torch.device("cuda")
    model.to(device)
    model.eval()
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        raise RuntimeError("Mistral has no BOS id")
    bos = torch.tensor([int(bos_id)], dtype=torch.long)
    dest = out_dir / "redundancy"
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    for domain, rows in windows.items():
        groups = [str(item["group_id"]) for item in rows]
        path = dest / f"{domain}.jsonl"
        finished = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    finished[record["sample_id"]] = record
        with path.open("a", encoding="utf-8") as handle:
            for index, window in enumerate(rows):
                if window["id"] in finished:
                    continue
                partner = choose_partner(index, groups)
                if partner is None:
                    raise RuntimeError(f"{domain} has no partner")
                bare = causal_nll(model, bos, window["y"], device)
                other = causal_nll(model, rows[partner]["h"], window["y"], device)
                record = {
                    "domain": domain,
                    "sample_id": window["id"],
                    "group_id": window["group_id"],
                    "partner_sample_id": rows[partner]["id"],
                    "partner_group_id": rows[partner]["group_id"],
                    "nll_bare": bare,
                    "nll_other": other,
                    "redundancy": bare - other,
                }
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                finished[window["id"]] = record
                if index % 20 == 0:
                    print(json.dumps({"event": "redundancy", "domain": domain, "done": index + 1, "n": len(rows)}), flush=True)
        values = [float(row["redundancy"]) for row in finished.values()]
        summary[domain] = {"n": len(values), "n_groups": len(set(groups)), **paired_bootstrap_ci(values)}
        write_json(dest / "summary.json", summary)
    release(model)


def score_new(kind: str, out_dir: Path) -> None:
    dest = out_dir / kind
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "done.json"
    if marker.is_file():
        print(json.dumps({"event": "skip", "stage": kind}), flush=True)
        return
    if kind == "autocompressor":
        model, tokenizer, device = load_model(MODEL_DIR, SOURCE_DIR)
        auditor_model = Auditor(model, device)
    else:
        runtime, tokenizer = load_runtime(ICAE_CKPT)
        auditor_model = runtime
        model = runtime.model
    summary = {}
    for domain in NEW_DOMAINS:
        windows = windows_from_docs(load_saved_docs(domain), tokenizer)
        print(json.dumps({"event": "score", "model": kind, "domain": domain, "n": len(windows)}), flush=True)
        if kind == "autocompressor":
            scored, geometry = score_windows(
                auditor_model, windows, task=domain, setting="h2048_r512", out_dir=dest, generate=False, tokenizer=None, max_new=0
            )
        else:
            scored, geometry = score_icae(auditor_model, windows, domain, "h2048_r512", dest)
        summary[domain] = {"n": len(scored), "decomposition": decompose(scored), "geometry": geometry}
        write_json(dest / "summary.json", summary)
    write_json(marker, {"ok": True})
    release(model, auditor_model)


def published_cell(model: str, domain: str) -> dict[str, Any]:
    if model == "autocompressor":
        if domain == "swe":
            blob = json.loads((PUBLISHED / "autocompressor_llama2_7b" / "swe_audit_summary.json").read_text())
            return blob["1a_r512"]["decomposition"]
        blob = json.loads((PUBLISHED / "autocompressor_llama2_7b" / "natural_text_audit_summary.json").read_text())
        key = "compact_bench_dev" if domain == "prose" else "locomo_validation_continuation"
        return blob[key]["s1"]["r512"]["decomposition"]
    blob = json.loads((PUBLISHED / "icae_mistral_7b" / "summary.json").read_text())
    if domain == "swe":
        return blob["swe"]["1a_r512"]["decomposition"]
    key = "compact_bench_dev" if domain == "prose" else "locomo_validation_continuation"
    return blob[key]["s1"]["r512"]["decomposition"]


def cell_view(decomposition: dict[str, Any], source: str) -> dict[str, Any]:
    return {
        "source": source,
        "n": decomposition["n"],
        "delta_total": decomposition["delta_total"],
        "delta_calib": decomposition["delta_calib"],
        "delta_content": decomposition["delta_content"],
        "share_calib": decomposition["share_calib"],
    }


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: values[index])
        out = [0.0] * len(values)
        start = 0
        while start < len(values):
            stop = start
            while stop + 1 < len(values) and values[order[stop + 1]] == values[order[start]]:
                stop += 1
            rank = (start + stop) / 2 + 1
            for index in range(start, stop + 1):
                out[order[index]] = rank
            start = stop + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return 0.0 if den == 0 else num / den


def permutation_spearman(xs: list[float], ys: list[float]) -> dict[str, float]:
    observed = spearman(xs, ys)
    total = 0
    extreme = 0
    for perm in permutations(range(len(ys))):
        total += 1
        value = spearman(xs, [ys[index] for index in perm])
        if abs(value) + 1e-12 >= abs(observed):
            extreme += 1
    return {"rho": observed, "permutation_p": extreme / total, "n": len(xs)}


def summarize(out_dir: Path) -> None:
    redundancy = json.loads((out_dir / "redundancy" / "summary.json").read_text(encoding="utf-8"))
    fresh = {
        "autocompressor": json.loads((out_dir / "autocompressor" / "summary.json").read_text(encoding="utf-8")),
        "icae": json.loads((out_dir / "icae" / "summary.json").read_text(encoding="utf-8")),
    }
    points = []
    table = {}
    for domain in REFERENCE + NEW_DOMAINS:
        table[domain] = {"redundancy": redundancy[domain]}
        for model in ("autocompressor", "icae"):
            if domain in NEW_DOMAINS:
                decomposition = fresh[model][domain]["decomposition"]
                source = "this run"
            else:
                decomposition = published_cell(model, domain)
                source = "published H=2048 R=512"
            view = cell_view(decomposition, source)
            table[domain][model] = view
            share = view["share_calib"]
            points.append(
                {
                    "domain": domain,
                    "model": model,
                    "n_share": view["n"],
                    "n_redundancy": redundancy[domain]["n"],
                    "redundancy": redundancy[domain]["mean"],
                    "redundancy_low": redundancy[domain]["ci_low"],
                    "redundancy_high": redundancy[domain]["ci_high"],
                    "share": share["mean"],
                    "share_low": share["ci_low"],
                    "share_high": share["ci_high"],
                    "share_excludes_zero": share["excludes_zero"],
                    "delta_total": view["delta_total"]["mean"],
                    "total_excludes_zero": view["delta_total"]["excludes_zero"],
                }
            )
    associations = {}
    for model in ("autocompressor", "icae"):
        rows = [row for row in points if row["model"] == model]
        associations[model] = {
            "all6": permutation_spearman([row["redundancy"] for row in rows], [row["share"] for row in rows]),
            "without_locomo": permutation_spearman(
                [row["redundancy"] for row in rows if row["domain"] != "locomo"],
                [row["share"] for row in rows if row["domain"] != "locomo"],
            ),
        }
    payload = {"points": points, "cells": table, "spearman": associations}
    write_json(out_dir / "spectrum.json", payload)
    print(json.dumps({"event": "summary", "spearman": associations}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "check-windows", "redundancy", "autocompressor", "icae", "summarize", "run-all"))
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.command in {"prepare", "run-all"} and not (DOC_DIR / "repo.jsonl").is_file():
        prepare()
    if args.command == "check-windows":
        tokenizer = mistral_tokenizer()
        found = {domain: len(rows) for domain, rows in reference_windows(tokenizer).items()}
        for domain in NEW_DOMAINS:
            rows = windows_from_docs(load_saved_docs(domain), tokenizer)
            found[domain] = len(rows)
            found[f"{domain}_groups"] = len({row["group_id"] for row in rows})
        print(json.dumps(found), flush=True)
        return
    if args.command in {"redundancy", "run-all"}:
        score_redundancy(out_dir)
    if args.command in {"autocompressor", "run-all"}:
        score_new("autocompressor", out_dir)
    if args.command in {"icae", "run-all"}:
        score_new("icae", out_dir)
    if args.command in {"summarize", "run-all"}:
        summarize(out_dir)


if __name__ == "__main__":
    main()
