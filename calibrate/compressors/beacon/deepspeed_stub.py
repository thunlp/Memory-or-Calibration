"""Inert stub for the Activation Beacon remote code.

`modeling_qwen2.py` contains `import deepspeed` inside functions that only run
under `is_deepspeed_zero3_enabled()`.  transformers' `check_imports` regex sees
the indented import and refuses to load the module unless the package exists.
We never enable ZeRO-3, so this stub is never used at runtime; it exists only to
pass the import check without installing the real (heavy) dependency.

Import path is injected via PYTHONPATH by the Beacon audit submit scripts.
"""

__version__ = "0.0.0+inert-stub"


class _Zero:
    class GatheredParameters:  # pragma: no cover - never reached
        def __init__(self, *args, **kwargs):
            raise RuntimeError("deepspeed stub: ZeRO-3 is not supported in this audit")


zero = _Zero()
