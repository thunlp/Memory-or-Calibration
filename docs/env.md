# Environment notes

The published audits were produced with the pinned environment
`$MOC_ROOT/omni-agent-memory/venvs/g0-tf4463` on NVIDIA H100 nodes.

## Path configuration (`MOC_ROOT`)

All audit scripts under `calibrate/` and the launch scripts under `scripts/` and
`calibrate/**/submit_*.sh` read one environment variable, `MOC_ROOT` (default
`~/moc_workspace`). Set it to a directory laid out like the original workspace,
or symlink your own copies into it:

```
$MOC_ROOT/
  compressors/                 # upstream repos + weights: AutoCompressor-Llama-2-7b-6k, AutoCompressors-main,
                               #   icae, icae-main, Mistral-7B-Instruct-v0.2, llama-7b(-hf), llama-7b-gist-1,
                               #   gisting-main, beacon-qwen-2-7b-instruct, FlagEmbedding
  models/                      # optional alternative llama-7b locations
  omni-agent-memory/
    outputs/                   # audit outputs (the per-sample results shipped in results/ mirror these)
      qformer_drift/           #   donor_drift/samples.jsonl (Q-Former five-arm audit) and the 16K SWE
                               #   cache read by the AutoCompressor audit
    models/                    # MiniCPM5-2.6B hf checkpoint used by the Q-Former audits, expected as
                               #   MiniCPM5-2.6B-step50-hf.chat_template_v1.2.0 (rename or symlink your copy)
    loop_memory/               # compact_bench / LoCoMo validation inputs
    venvs/                     # optional virtualenvs referenced by the submit_*.sh scripts
  locomo10.json
  .cache/huggingface           # HF_HOME default for the Beacon setup scripts
```

```bash
export MOC_ROOT=/path/to/workspace
```

Weights and raw corpora are not shipped; obtain them from their upstream
Hugging Face pages (see `THIRD_PARTY_NOTICES.md`). The `submit_*.sh` files are
historical cluster templates and may need scheduler-specific edits.

## Minimal requirements

`requirements.txt` and the `audit` extra of `pyproject.toml` give **minimum**
versions, not an exact lock; the published runs used the pinned virtualenv
named at the top of this page. `pip install -e ".[audit]"` covers the
model-side audits. The CPU self-check, table rebuilds and `examples/` need only
the standard library and run from a git checkout (the sdist/wheel carry only
the `calibrate` package). Full audits also need the upstream compressor
repositories and downloaded weights.

## Known pitfalls

1. The cluster pods do not have outbound GitHub/Hugging Face access. Stage
   weights and datasets on shared storage before launching.
2. The base image's default Python may load a `transformers` version without
   `is_torch_fx_available`; use a virtualenv with the versions above.
3. Q-Former/BF16 audit paths should use `torch.inference_mode()`; without it,
   long 32K forwards build autograd graphs and exhaust 80GB H100 memory.
4. Beacon's remote code imports `deepspeed` at module import time. Use the
   included inert stub if deepspeed is not needed.
5. Beacon requires explicit `position_ids`; relying on the checkpoint to build
   them raises an `AttributeError`.
6. Qwen2's stock chat template drops structured `tool_calls`. Use
   `tool-aware` rendering for Activation Beacon inputs.
7. BF16 is not sufficient for the Beacon equivalence claim: native-vs-Beacon
   NLL differed by 3.1e-2/6.8e-2. The published audit uses fp32.
8. `calibrate/qformer/audit_qformer_series.py` uses the 32K Q-Former cache. Do not substitute a
   tokenizer or cache without re-running the fingerprint checks.

## Hardware

- Main audit cells: one H100 per process is sufficient.
- Q-Former training: 500 steps / effective batch 32 took 1.066 h on 8xH100.
- Existing-checkpoint step curves: CPU launch plus one H100 per series.
