# Third-party notices

Our code is MIT-licensed. The following upstream assets are **not** bundled:

- AutoCompressor (`princeton-nlp/AutoCompressor-Llama-2-7b-6k`)
- ICAE (Mistral-7B pretrained and instruction-tuned releases)
- Gist (`jayelm/llama-7b-gist-1` and its LLaMA-1 base)
- Activation Beacon (`namespace-Pt/beacon-qwen-2-7b-instruct`)
- SWE-bench / SWE agent trajectories
- Compact-Bench
- LoCoMo
- Alpaca+
- CodeSearchNet
- Hermes function-calling data
- GSM8K

Each remains governed by its original license. Do not add weights or raw data
to a public repository without checking those terms. Change the root LICENSE
if any upstream license is incompatible with MIT.

## Adapted source code

The repository is MIT-licensed except for the portions listed here, which
remain under their original license.

| File | Adapted from | License |
|---|---|---|
| `calibrate/audit/audit_public_gist.py`: the LLaMA-1 forward pass with gist offsets (`rotate_half`, `apply_rotary_pos_emb`, `GistLlamaModel._causal_mask`, `Gist*` modules) | [Hugging Face transformers](https://github.com/huggingface/transformers) v4.28.0: `src/transformers/models/llama/modeling_llama.py`, Copyright 2022 EleutherAI and the HuggingFace Inc. team (itself based on EleutherAI's GPT-NeoX library and the GPT-NeoX and OPT implementations in transformers); `src/transformers/models/bart/modeling_bart.py` (`_make_causal_mask`), Copyright 2021 The Fairseq Authors and The HuggingFace Inc. team. [jayelm/gisting](https://github.com/jayelm/gisting) commit `af62a64` `src/gist_llama.py` | Apache-2.0, text in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) |

The changes are described in the header of the file. Neither transformers
v4.28.0 nor gisting at `af62a64` ships a NOTICE file.

Code that is only imported at run time from a user-provided checkout
(AutoCompressors, gisting's `src/data/gist.py`, ICAE, Activation Beacon remote
code) is not redistributed here.
