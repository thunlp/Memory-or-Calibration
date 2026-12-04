# Data and provenance

This release distributes derived windows, identifiers and outputs. It does not
redistribute the underlying corpora or model weights.

| Source | Use | Redistribution |
|---|---|---|
| SWE-bench / SWE agent trajectories | 32K history, recent, target windows | window IDs and token counts only |
| Compact-Bench | prose continuation; dev sessions ordered by `sha256(session_id)` | no raw sessions |
| LoCoMo | long-dialogue continuation and QA | no raw conversations |
| Alpaca+ `validation_unseen` | first 200 short instructions | no raw prompts |
| CodeSearchNet Python train | repository code / same-repo controls | no raw code |
| Hermes function calling | calls domain | derived windows only |
| GSM8K | arithmetic domain | derived windows only |

## SWE windows

The SWE cache uses schema v4:

- history budgets 2048 / 4096 / 32768;
- recent budgets 128 / 512 / 1024;
- target budget 256;
- sample ID: `<instance_id>:u<ordinal>:target`;
- group: trajectory `instance_id`;
- dataset split is trajectory-level and never row-level.

The main `tab:a-strata` allocation is fixed:

```text
256 windows
18 trajectories
9 repositories
180 cross-repo donors
76 same-repo donors
```

No per-sample file contains source prompts or reference answers.
`results/per_sample/` contains NLLs, identifiers and model-generated text only;
Alpaca+ rows identify their instruction by a hash (`alpaca_instr:` + the first
12 hex digits of its SHA-256). Raw corpora must be obtained under their
original licenses.

## Window and cell names

Directory and file names encode the audit cell:

- `1a` / `1b` — SWE history budget of 2048 / 4096 tokens.
- `r128` / `r512` — recent raw budget of 128 / 512 tokens.
- `h2048` — 2048-token history used for the domain-spectrum rows.
- `s1` / `s2` — Compact-Bench / LoCoMo history of one or two compressed
  2048-token segments, i.e. H = 2048 / 4096 (AutoCompressor: 50 / 100 summary
  vectors). Compact-Bench has 200 / 110 non-overlapping windows from 40 dev
  sessions; LoCoMo has 16 / 8 windows from conversations conv-47 and conv-48.
- `donor_drift` — mismatch donors re-drawn by trajectory drift, the
  `tab:a-strata` convention (180 cross-repo / 76 same-repo donors).
- `step_XXXXXX` — Q-Former checkpoint audit after that many training steps.

## Licenses

Check each upstream project before redistributing checkpoints or raw data:
AutoCompressor, ICAE, Gist, Activation Beacon, SWE-bench, Compact-Bench,
LoCoMo, Alpaca+, CodeSearchNet, Hermes and GSM8K each have separate terms.
Our derived window indices and audit code are MIT-licensed, except the adapted
Apache-2.0 portions listed in `THIRD_PARTY_NOTICES.md`.
