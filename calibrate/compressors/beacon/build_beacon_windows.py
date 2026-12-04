#!/usr/bin/env python3
"""Build Beacon audit windows by re-tokenizing the audited SWE targets for Qwen2.

The main five-arm audit scored MiniCPM/Llama token windows.  Activation Beacon
has its own tokenizer, so (allowing N to change) we
re-render the *same* target Units with the Qwen2-Instruct chat template and take
`old_ids[-H:]`, `recent_ids[-R:]`, `target_ids[:T]`.  Sample IDs therefore stay
identical to the audited rows (`<instance>:uNNNNNN:target`) wherever the Qwen2
budgets still fit.

Prose grid (compact-bench S=1, R=512) reuses the main audit's own document
loader and round-robin continuation windowing.

Outputs (per setting) a `.pt` holding a list of dicts with int64 tensors h/r/y
plus provenance, and one `windows_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
# unit_data and the public-compressor window builders live in calibrate/audit/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "audit"))

# Qwen2-Instruct's stock template renders only `content`, but the audited SWE
# assistant turns carry their action in `tool_calls` with empty content.  This
# template keeps Qwen2's token format while serialising the tool call with the
# same XML shape the MiniCPM template produced for the main audit.
TOOL_AWARE_TEMPLATE = """{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}<|im_start|>system
You are a helpful assistant.<|im_end|>
{% endif %}<|im_start|>{{ message['role'] }}
{% if message['content'] %}{{ message['content'] }}{% endif %}{% if message['tool_calls'] %}{% for call in message['tool_calls'] %}<function name="{{ call['function']['name'] }}">{% for k, v in call['function']['arguments'].items() %}<param name="{{ k }}">{{ v }}</param>{% endfor %}</function>{% endfor %}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def index_data_files(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(root.glob("*/*.json")):
        index.setdefault(path.stem, path)
    return index


def parse_sample_id(sample_id: str) -> tuple[str, int]:
    instance, _, tail = sample_id.partition(":u")
    if not tail:
        raise ValueError(f"unexpected sample id {sample_id!r}")
    return instance, int(tail.split(":")[0])


def build_swe(args, tokenizer, drift: list[dict], files: dict[str, Path]) -> dict[str, list[dict]]:
    from unit_data import _load_trajectory, render_unit_windows

    settings = [("1a_r512", 2048, 512), ("1a_r128", 2048, 128)]
    out: dict[str, list[dict]] = {name: [] for name, _, _ in settings}
    stats = {name: Counter() for name, _, _ in settings}
    trajectories: dict[str, object] = {}
    donors = {str(row["sample_id"]): str(row["conditions"]["MismatchMemory"]["mismatch_partner_sample"]) for row in drift}

    # Render with the production cache budgets (32K old / 1K recent) and then
    # slice the audit's H/R suffixes, exactly like make_swe_windows does on the
    # MiniCPM cache.  Rendering directly at H=2048/R=512 would only keep early
    # units and silently drop the audited targets.
    render_old, render_recent = 32768, 1024

    def rendered_window(sample_id: str):
        instance, ordinal = parse_sample_id(sample_id)
        if instance not in files:
            return None, "missing_file"
        if instance not in trajectories:
            try:
                trajectories[instance] = _load_trajectory(str(files[instance]), instance, reasoning_mode="drop")
            except Exception as exc:  # noqa: BLE001
                trajectories[instance] = exc
        trajectory = trajectories[instance]
        if isinstance(trajectory, Exception):
            return None, "load_error"
        units = trajectory.units
        candidates = [unit for unit in units if unit.ordinal == ordinal]
        if not candidates:
            return None, "missing_unit"
        target_index = units.index(candidates[0])
        rendered = render_unit_windows(tokenizer, units, target_index, render_old, render_recent, 256, 0)
        if rendered is None:
            return None, "over_budget"
        return rendered, "ok"

    for row in drift:
        sample_id = str(row["sample_id"])
        donor_id = donors.get(sample_id)
        for name, history, recent in settings:
            rendered, reason = rendered_window(sample_id)
            if rendered is None:
                stats[name][reason] += 1
                continue
            if args.window_mode == "contiguous":
                raw = rendered["full_raw_ids"]
                if len(raw) < history + recent:
                    stats[name]["short_raw"] += 1
                    continue
                h = raw[-(history + recent) : -recent]
                r = raw[-recent:]
            else:
                h = rendered["old_ids"][-history:]
                r = rendered["recent_ids"][-recent:]
            y = rendered["target_ids"][:256]
            if len(h) != history or len(r) != recent or not y:
                stats[name]["short_window"] += 1
                continue
            donor_h = None
            if donor_id:
                donor_rendered, donor_reason = rendered_window(donor_id)
                if donor_rendered is not None:
                    if args.window_mode == "contiguous":
                        donor_raw = donor_rendered["full_raw_ids"]
                        if len(donor_raw) >= history + recent:
                            donor_h = donor_raw[-(history + recent) : -recent]
                        else:
                            donor_reason = "short_raw"
                    elif len(donor_rendered["old_ids"]) >= history:
                        donor_h = donor_rendered["old_ids"][-history:]
                    else:
                        donor_reason = "short_window"
                    if donor_h is None:
                        stats[name][f"donor_{donor_reason}"] += 1
                else:
                    stats[name][f"donor_{donor_reason}"] += 1
            out[name].append(
                {
                    "sample_id": sample_id,
                    "group_id": parse_sample_id(sample_id)[0],
                    "donor_sample_id": donor_id,
                    "h": torch.tensor(h, dtype=torch.long),
                    "r": torch.tensor(r, dtype=torch.long),
                    "y": torch.tensor(y, dtype=torch.long),
                    "donor_h": None if donor_h is None else torch.tensor(donor_h, dtype=torch.long),
                }
            )
            stats[name]["kept"] += 1
    args.stats["swe"] = {name: dict(counter) for name, counter in stats.items()}
    return out


def build_prose(args, tokenizer) -> dict[str, list[dict]]:
    from audit_public_autocompressor import COMPACT_PATH, load_compact_dev_text
    from audit_public_icae import continuation_windows

    docs = load_compact_dev_text(COMPACT_PATH, tokenizer, 40)
    windows = continuation_windows(docs, 2048, 512, 256, args.prose_n)
    rows = []
    for window in windows:
        rows.append(
            {
                "sample_id": window["id"],
                "group_id": window["group_id"],
                "donor_sample_id": None,
                "h": window["h"].long(),
                "r": window["r"].long(),
                "y": window["y"].long(),
                "donor_h": None,
            }
        )
    # Deterministic mismatch donors from a different document, matching choose_partner.
    groups = [row["group_id"] for row in rows]
    for index, row in enumerate(rows):
        for shift in range(1, len(groups)):
            partner = (index + shift) % len(groups)
            if groups[partner] != groups[index]:
                row["donor_sample_id"] = rows[partner]["sample_id"]
                row["donor_h"] = rows[partner]["h"].clone()
                break
    args.stats["prose"] = {"s1_r512": {"docs": len(docs), "kept": len(rows)}}
    return {"s1_r512": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=f"{MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct")
    parser.add_argument(
        "--drift-samples",
        default=f"{MOC_ROOT}/omni-agent-memory/outputs/qformer_drift/donor_drift/samples.jsonl",
    )
    parser.add_argument("--data-root", default=f"{MOC_ROOT}/omni-agent-memory/data/agent-history-v2-eval11-20260814")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "windows",
    )
    parser.add_argument("--prose-n", type=int, default=200)
    parser.add_argument(
        "--window-mode",
        default="contiguous",
        choices=("contiguous", "split"),
        help="contiguous: H and R are adjacent slices of the rendered raw context; "
        "split: main-audit style, last H of old_ids and last R of recent_ids",
    )
    parser.add_argument("--skip-swe", action="store_true")
    parser.add_argument("--skip-prose", action="store_true")
    parser.add_argument("--chat-template", default="tool_aware", choices=("tool_aware", "stock"))
    args = parser.parse_args()
    args.stats = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    if args.chat_template == "tool_aware":
        tokenizer.chat_template = TOOL_AWARE_TEMPLATE
    drift = [json.loads(line) for line in Path(args.drift_samples).read_text().splitlines() if line.strip()]
    groups: dict[str, list[dict]] = {}
    if not args.skip_swe:
        files = index_data_files(Path(args.data_root))
        groups.update(build_swe(args, tokenizer, drift, files))
    if not args.skip_prose:
        groups.update(build_prose(args, tokenizer))

    for name, rows in groups.items():
        path = args.out_dir / f"beacon_windows_{name}.pt"
        torch.save(rows, path)
        print(json.dumps({"event": "windows", "setting": name, "n": len(rows), "path": str(path)}), flush=True)
    meta = {
        "model_dir": args.model_dir,
        "tokenizer": getattr(tokenizer, "name_or_path", ""),
        "chat_template_sha": __import__("hashlib").sha256((getattr(tokenizer, "chat_template", "") or "").encode()).hexdigest(),
        "drift_samples": args.drift_samples,
        "data_root": args.data_root,
        "window_mode": args.window_mode,
        "chat_template": args.chat_template,
        "stats": args.stats,
        "tokenizer_vocab": int(tokenizer.vocab_size),
    }
    (args.out_dir / "windows_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
