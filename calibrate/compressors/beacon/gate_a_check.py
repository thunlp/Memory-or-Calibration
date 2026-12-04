#!/usr/bin/env python3
"""Gate A for Beacon audit (Activation Beacon).

Checks, all on the released `namespace-Pt/beacon-qwen-2-7b-instruct` weights:

  A1 official PPL sanity
     - `ppl_lossless_8k` (beacon wrapper, ratio 0, single window) must agree
       with `ppl_native_8k` (plain LM, `_enable_beacon = False`) to < 1e-4 rel.
     - `ppl_ratio8_8k` must be finite and <= 2x the lossless PPL.
  A2 `max_abs(RawRecent - Recent) < 1e-5`
  A3 `max_abs(RawGold - Full) < 1e-5`

Definitions (identical to the Q-Former raw-reference audit):
  Recent    = NLL(Y | R)      through the compressor's model (here: beacon
              wrapper with ratio 0, i.e. no compression and no beacon tokens)
  RawRecent = NLL(Y | R)      through the plain LM
  Full      = NLL(Y | H, R)   through the compressor's model (lossless)
  RawGold   = NLL(Y | H, R)   through the plain LM

All equivalence numbers are computed in float32; the checkpoint is loaded once
and `torch.use_deterministic_algorithms` is left off (single forward passes are
deterministic on a fixed input anyway).

Writes into --out-dir:
  gate_a_ppl.json, gate_a_equiv.json, gate_a_status.json
and, if any check fails, gate_a_failure.json with the diagnosis.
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
from probe_beacon import nll_beacon, nll_full_sequence, nll_native  # noqa: E402

THRESHOLD = 1e-5


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def ppl(loss: float) -> float:
    return float(math.exp(loss))


_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=f"{MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "gate_a",
    )
    parser.add_argument("--ppl-tokens", type=int, default=8192)
    parser.add_argument("--n-equiv", type=int, default=5)
    parser.add_argument("--equiv-tokens", type=int, default=2816)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny inputs to validate the model API in ~2 min before the real gate",
    )
    args = parser.parse_args()
    if args.smoke:
        args.ppl_tokens = min(args.ppl_tokens, 2048)
        args.n_equiv = 1
        args.equiv_tokens = min(args.equiv_tokens, 2816)
        args.skip_generation = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    import transformers

    status: dict = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": args.model_dir,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "checks": {},
    }
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model.to("cuda").eval()
    status["load_seconds"] = round(time.time() - t0, 1)
    status["device"] = torch.cuda.get_device_name(0)

    example = json.loads((Path(args.model_dir) / "infbench.json").read_text())
    doc = tokenizer(example["context"], return_tensors="pt", add_special_tokens=False).input_ids[0]
    status["doc_tokens"] = int(doc.numel())
    if doc.numel() < args.ppl_tokens + 1024:
        repeat = (args.ppl_tokens + 1024) // max(1, doc.numel()) + 1
        doc = doc.repeat(repeat)
    doc = doc.to("cuda")

    # ---------------- A1: PPL sanity ----------------
    n = args.ppl_tokens
    seq = doc[:n]
    native_loss, n_native = nll_full_sequence(model, seq, "native")
    lossless_loss, n_lossless = nll_full_sequence(model, seq, "beacon", ratio=0, window=n, stride=n)
    ratio8_loss, n_r8 = nll_full_sequence(model, seq, "beacon", ratio=8, window=2048, stride=2048)
    sizes_r8 = list(model.memory._all_beacon_sizes)
    torch.cuda.empty_cache()
    rel_gap = abs(lossless_loss - native_loss) / max(1e-9, abs(native_loss))
    ppl_payload = {
        "ppl_tokens": n,
        "ppl_native_8k": ppl(native_loss),
        "ppl_lossless_8k": ppl(lossless_loss),
        "ppl_ratio8_8k": ppl(ratio8_loss),
        "nll_native_8k": native_loss,
        "nll_lossless_8k": lossless_loss,
        "nll_ratio8_8k": ratio8_loss,
        "lossless_vs_native_rel_gap": rel_gap,
        "ratio8_over_lossless": ppl(ratio8_loss) / max(1e-9, ppl(lossless_loss)),
        "ratio8_beacon_sizes": sizes_r8,
        "valid_tokens": {"native": n_native, "lossless": n_lossless, "ratio8": n_r8},
    }
    write(args.out_dir / "gate_a_ppl.json", ppl_payload)
    status["checks"]["official_ppl_sanity_passed"] = bool(
        rel_gap < 1e-4 and math.isfinite(ratio8_loss) and ppl_payload["ratio8_over_lossless"] <= 2.0
    )
    print(json.dumps({"event": "ppl", **ppl_payload}), flush=True)

    if not args.skip_generation:
        # Evidence only: the model card's usage example is not part of the
        # gate criteria, and a generation-side quirk must not mask the
        # numerical checks.
        try:
            model.memory.set(beacon_ratio=[8], beacon_ratio_mix="sequence", beacon_window=2048, beacon_stride=2048)
            model.memory.reset()
            messages = [{"role": "user", "content": example["context"]}]
            inputs = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to("cuda")
            t1 = time.time()
            with torch.inference_mode():
                gen = model.generate(
                    **inputs, do_sample=False, top_p=1, temperature=1, max_new_tokens=20
                )[:, inputs["input_ids"].shape[1] :]
            prediction = tokenizer.decode(gen[0], skip_special_tokens=True)
            gen_payload = {
                "input_length": int(inputs["input_ids"].shape[1]),
                "seconds": round(time.time() - t1, 1),
                "prediction": prediction,
                "reference_answer": example.get("answer"),
                "nonempty": bool(prediction.strip()),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            gen_payload = {"nonempty": None, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps({"event": "generation_error", **gen_payload}), flush=True)
        write(args.out_dir / "gate_a_generation.json", gen_payload)
        status["checks"]["readme_generation_nonempty"] = gen_payload["nonempty"]
        print(json.dumps({"event": "generation", **gen_payload}), flush=True)

    # ---------------- A2/A3: equivalence on real windows ----------------
    rows = []
    span = args.equiv_tokens
    stride = max(span, (doc.numel() - span) // max(1, args.n_equiv - 1) if args.n_equiv > 1 else span)
    for index in range(args.n_equiv):
        start = index * stride
        if start + span > doc.numel():
            break
        window = doc[start : start + span]
        history, recent, target = window[:2048], window[2048:2560], window[2560:]
        raw_recent, _ = nll_native(model, recent, target)
        recent_beacon, _, _ = nll_beacon(model, recent, target, ratio=0, window=span - 2048, stride=span - 2048)
        raw_gold, _ = nll_native(model, torch.cat([history, recent]), target)
        full_beacon, _, sizes = nll_beacon(
            model, torch.cat([history, recent]), target, ratio=0, window=span, stride=span
        )
        row = {
            "index": index,
            "offset": int(start),
            "raw_recent": raw_recent,
            "recent": recent_beacon,
            "raw_gold": raw_gold,
            "full": full_beacon,
            "abs_recent_gap": abs(raw_recent - recent_beacon),
            "abs_full_gap": abs(raw_gold - full_beacon),
            "full_beacon_sizes": sizes,
        }
        rows.append(row)
        torch.cuda.empty_cache()
        print(json.dumps({"event": "equiv", **row}), flush=True)

    if not rows:
        raise SystemExit("no equivalence windows were evaluated")
    recent_gap = max(row["abs_recent_gap"] for row in rows)
    full_gap = max(row["abs_full_gap"] for row in rows)
    equiv = {
        "threshold": THRESHOLD,
        "n": len(rows),
        "max_abs_raw_recent_minus_recent": recent_gap,
        "max_abs_raw_gold_minus_full": full_gap,
        "rows": rows,
    }
    write(args.out_dir / "gate_a_equiv.json", equiv)
    status["checks"]["max_abs_raw_recent_minus_recent"] = recent_gap
    status["checks"]["max_abs_raw_gold_minus_full"] = full_gap
    status["checks"]["raw_recent_pass"] = recent_gap < THRESHOLD
    status["checks"]["raw_gold_pass"] = full_gap < THRESHOLD

    passed = bool(
        status["checks"].get("official_ppl_sanity_passed")
        and status["checks"]["raw_recent_pass"]
        and status["checks"]["raw_gold_pass"]
    )
    status["verdict"] = "pass" if passed else "fail"
    status["elapsed_seconds"] = round(time.time() - t0, 1)
    write(args.out_dir / "gate_a_status.json", status)
    if not passed:
        write(
            args.out_dir / "gate_a_failure.json",
            {
                "verdict": "fail",
                "threshold": THRESHOLD,
                "checks": status["checks"],
                "diagnosis": "Gate A failed; Beacon audit must stop. Do not interpolate numbers.",
            },
        )
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
