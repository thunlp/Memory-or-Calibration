"""Behavioral scoring and real autoregressive generation for the Q-Former text-unit audits.

This module intentionally depends only on PyTorch and the Python standard
library.  In particular, it can be imported in small CPU-only tests without
loading a Transformers model.
"""

from __future__ import annotations

import html
import importlib
import inspect
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence
from xml.etree import ElementTree

import torch


_FUNCTION_BLOCK_RE = re.compile(
    r"<function\b(?P<attrs>[^>]*)>(?P<body>.*?)</function\s*>",
    re.IGNORECASE | re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<param\b(?P<attrs>[^>]*)>(?P<value>.*?)</param\s*>",
    re.IGNORECASE | re.DOTALL,
)
_NAME_ATTR_RE = re.compile(
    r"\bname\s*=\s*(?P<quote>['\"])(?P<name>.*?)(?P=quote)",
    re.IGNORECASE | re.DOTALL,
)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_PHASE0_PARSER: Callable[[str], Any] | None = None
_PHASE0_IMPORT_ATTEMPTED = False


@dataclass(frozen=True)
class _ParseResult:
    calls: list[dict[str, Any]]
    valid: bool


class _CacheUnavailable(RuntimeError):
    """Internal signal used to retry generation without a KV cache."""


def _load_phase0_parser() -> Callable[[str], Any] | None:
    """Load the base trainer (``phase0``, not included) lazily so this module stays usable without Transformers."""
    global _PHASE0_IMPORT_ATTEMPTED, _PHASE0_PARSER
    if not _PHASE0_IMPORT_ATTEMPTED:
        _PHASE0_IMPORT_ATTEMPTED = True
        try:
            module = importlib.import_module("phase0.train_memory")
            parser = getattr(module, "parse_tool_calls_from_text", None)
            if callable(parser):
                _PHASE0_PARSER = parser
        except (ImportError, ModuleNotFoundError):
            _PHASE0_PARSER = None
    return _PHASE0_PARSER


def _attribute_name(attributes: str) -> str | None:
    match = _NAME_ATTR_RE.search(attributes)
    return html.unescape(match.group("name")).strip() if match else None


def _decode_xml_value(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("<![CDATA[") and stripped.endswith("]]>"):
        return stripped[9:-3]
    return html.unescape(value)


def _normalize_calls(calls: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for call in calls or []:
        if not isinstance(call, Mapping):
            continue
        function = call.get("function", call)
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        arguments = function.get("arguments", {})
        if not name:
            continue
        if isinstance(arguments, str):
            arguments = {"arguments": arguments}
        if not isinstance(arguments, Mapping):
            arguments = {"arguments": arguments}
        normalized.append(
            {
                "name": str(name),
                "arguments": {str(key): value for key, value in arguments.items()},
            }
        )
    return normalized


def _fallback_parse(text: str) -> _ParseResult:
    text = text or ""
    calls: list[dict[str, Any]] = []
    structurally_valid = True
    blocks = list(_FUNCTION_BLOCK_RE.finditer(text))

    open_functions = len(re.findall(r"<function\b", text, re.IGNORECASE))
    close_functions = len(re.findall(r"</function\s*>", text, re.IGNORECASE))
    if open_functions != close_functions or open_functions != len(blocks):
        structurally_valid = False

    for block in blocks:
        name = _attribute_name(block.group("attrs"))
        body = block.group("body")
        arguments: dict[str, Any] = {}
        param_blocks = list(_PARAM_BLOCK_RE.finditer(body))
        open_params = len(re.findall(r"<param\b", body, re.IGNORECASE))
        close_params = len(re.findall(r"</param\s*>", body, re.IGNORECASE))
        if not name or open_params != close_params or open_params != len(param_blocks):
            structurally_valid = False
            continue
        for param in param_blocks:
            key = _attribute_name(param.group("attrs"))
            if not key or key in arguments:
                structurally_valid = False
                continue
            arguments[key] = _decode_xml_value(param.group("value"))
        calls.append({"name": name, "arguments": arguments})

        # ElementTree catches malformed attributes/tags while CDATA remains
        # valid XML. Values containing unescaped markup use the regex fallback
        # but are correctly marked invalid.
        try:
            ElementTree.fromstring(block.group(0))
        except ElementTree.ParseError:
            structurally_valid = False

    return _ParseResult(calls=calls, valid=bool(calls) and structurally_valid)


def _parse_tool_calls_with_validity(text: str) -> _ParseResult:
    fallback = _fallback_parse(text)
    parser = _load_phase0_parser()
    if parser is None:
        return fallback
    try:
        phase0_calls = _normalize_calls(parser(text or ""))
    except (AttributeError, KeyError, TypeError, ValueError):
        return fallback
    # The base trainer's parser is canonical for the XML dialect. The local parser supplements
    # it for quoting/entity variants and supplies strict validity information.
    calls = (
        phase0_calls
        if phase0_calls == fallback.calls
        else (fallback.calls or phase0_calls)
    )
    return _ParseResult(calls=calls, valid=fallback.valid and bool(calls))


def parse_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
    """Parse MiniCPM ``<function>/<param>`` XML into name/argument mappings.

    The base trainer's parser is used when importable. A stricter local parser handles
    malformed output, single-quoted attributes, entities, and isolated tests.
    """
    return _parse_tool_calls_with_validity(text).calls


parse_minicpm_tool_calls = parse_tool_calls_from_text


def _decode(tokenizer: Any, ids: Sequence[int], skip_special_tokens: bool) -> str:
    try:
        return str(tokenizer.decode(ids, skip_special_tokens=skip_special_tokens))
    except TypeError:
        return str(tokenizer.decode(ids))


TURN_END_TOKEN = "<|im_end|>"


def resolve_turn_end_token_id(tokenizer: Any) -> int | None:
    """Resolve the token that closes an assistant turn in this chat format.

    ``tokenizer.eos_token_id`` is not that token. MiniCPM ends a turn with
    ``<|im_end|>`` and never emits ``</s>``, so stopping on the tokenizer EOS
    lets every sample run to the length cap. The vendor's own ``infer.py``
    stops on ``[eos_token_id, 130073]``.
    """
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(converter):
        try:
            token_id = converter(TURN_END_TOKEN)
        except (KeyError, TypeError, ValueError):
            token_id = None
        # Unknown tokens map to the unk id instead of raising, so an absent
        # turn terminator is indistinguishable from unk without this guard.
        unknown = getattr(tokenizer, "unk_token_id", None)
        if isinstance(token_id, int) and token_id >= 0 and token_id != unknown:
            return int(token_id)
    fallback = getattr(tokenizer, "eos_token_id", None)
    return int(fallback) if isinstance(fallback, int) else None


def stop_token_ids(tokenizer: Any) -> list[int]:
    """Every id that ends a turn, mirroring the vendor inference script."""
    resolved: list[int] = []
    candidates = (
        resolve_turn_end_token_id(tokenizer),
        getattr(tokenizer, "eos_token_id", None),
    )
    for candidate in candidates:
        if isinstance(candidate, int) and candidate >= 0 and candidate not in resolved:
            resolved.append(int(candidate))
    return resolved


def _normalize_stop_ids(eos_id: int | Iterable[int] | None) -> list[int]:
    if eos_id is None:
        return []
    if isinstance(eos_id, int):
        return [int(eos_id)]
    return [int(token) for token in eos_id]


def _matches_stop(token_ids: torch.Tensor, stop_ids: Sequence[int]) -> torch.Tensor:
    hit = torch.zeros_like(token_ids, dtype=torch.bool)
    for stop in stop_ids:
        hit |= token_ids.eq(stop)
    return hit


def parse_action(text: str) -> dict[str, Any]:
    """Return the first structured action plus explicit XML validity.

    Plain assistant text is a valid non-tool action. Text that attempts to
    open a ``<function>`` block is valid only when all function/parameter XML
    is complete and at least one call can be parsed.
    """
    parsed = _parse_tool_calls_with_validity(text)
    attempted_tool_call = bool(re.search(r"<function\b", text or "", re.IGNORECASE))
    first = parsed.calls[0] if parsed.calls else {"name": "", "arguments": {}}
    return {
        "valid": parsed.valid if attempted_tool_call else True,
        "is_tool_call": bool(parsed.calls),
        "tool_name": first["name"],
        "arguments": first["arguments"],
        "tool_calls": parsed.calls,
        "text": text or "",
    }


def decode_generated_ids(
    tokenizer: Any,
    generated_ids: torch.Tensor | Sequence[Sequence[int]],
    *,
    eos_id: int | Iterable[int] | None = None,
    pad_id: int | None = None,
    skip_special_tokens: bool = False,
) -> tuple[list[str], list[list[int]]]:
    """Trim generated rows at a stop token or padding, then decode them.

    Both sides of a behavioral comparison must pass through this function so
    that trimming and decoding are identical. Two properties matter:

    - ``skip_special_tokens`` defaults to ``False`` because the tool-call
      syntax is made of special tokens (``<function`` and ``</function>`` are
      single ids, flagged special). Stripping them deletes the syntax and no
      call can be parsed out of a byte-perfect answer.
    - Padding is checked before the stop tokens, so a row padded with an id
      that also terminates a turn cannot leak that token into the text.
    """
    stop_ids = _normalize_stop_ids(eos_id)
    rows = generated_ids.detach().cpu().tolist() if torch.is_tensor(generated_ids) else generated_ids
    texts: list[str] = []
    trimmed_rows: list[list[int]] = []
    for raw_row in rows:
        row: list[int] = []
        for raw_token in raw_row:
            token = int(raw_token)
            if pad_id is not None and token == pad_id:
                break
            row.append(token)
            if token in stop_ids:
                break
        trimmed_rows.append(row)
        texts.append(_decode(tokenizer, row, skip_special_tokens))
    return texts, trimmed_rows


def _callable_accepts(function: Callable[..., Any], name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return True
    return name in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _model_call(model: Any, **kwargs: Any) -> Any:
    forward = getattr(model, "forward", model)
    filtered = {
        name: value
        for name, value in kwargs.items()
        if _callable_accepts(forward, name)
    }
    return model(**filtered)


def _output_value(outputs: Any, name: str, tuple_index: int | None = None) -> Any:
    if isinstance(outputs, Mapping):
        return outputs.get(name)
    value = getattr(outputs, name, None)
    if value is not None:
        return value
    if tuple_index is not None and isinstance(outputs, (tuple, list)) and len(outputs) > tuple_index:
        return outputs[tuple_index]
    return None


def _last_active_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, prefix_length]")
    active = attention_mask.to(dtype=torch.bool)
    if not bool(active.any(dim=1).all()):
        raise ValueError("every prefix must contain at least one unmasked token")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (active * positions.unsqueeze(0)).max(dim=1).values


def _next_token(logits: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError("model logits must have shape [batch, sequence, vocabulary]")
    if indices is None:
        step_logits = logits[:, -1, :]
    else:
        batch = torch.arange(logits.shape[0], device=logits.device)
        step_logits = logits[batch, indices, :]
    return step_logits.argmax(dim=-1)


def _position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    positions = attention_mask.long().cumsum(dim=-1) - 1
    return positions.clamp_min(0)


def _generate_cached(
    model: Any,
    prefix_inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    stop_ids: Sequence[int],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    forward = getattr(model, "forward", model)
    if not _callable_accepts(forward, "use_cache"):
        raise _CacheUnavailable("model does not accept use_cache")

    position_ids = _position_ids(attention_mask)
    outputs = _model_call(
        model,
        inputs_embeds=prefix_inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        return_dict=True,
    )
    logits = _output_value(outputs, "logits", 0)
    past = _output_value(outputs, "past_key_values", 1)
    if logits is None or past is None:
        raise _CacheUnavailable("model did not return logits and past_key_values")

    batch_size = prefix_inputs_embeds.shape[0]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=prefix_inputs_embeds.device)
    generated: list[torch.Tensor] = []
    generated_mask: list[torch.Tensor] = []
    next_ids = _next_token(logits, _last_active_indices(attention_mask))
    full_mask = attention_mask

    for step in range(max_new_tokens):
        active = ~finished
        next_ids = torch.where(active, next_ids, torch.full_like(next_ids, pad_id))
        generated.append(next_ids)
        generated_mask.append(active.to(dtype=attention_mask.dtype))
        if stop_ids:
            finished |= active & _matches_stop(next_ids, stop_ids)
        if bool(finished.all()) or step + 1 == max_new_tokens:
            break

        full_mask = torch.cat((full_mask, generated_mask[-1].unsqueeze(1)), dim=1)
        outputs = _model_call(
            model,
            input_ids=next_ids.unsqueeze(1),
            attention_mask=full_mask,
            position_ids=_position_ids(full_mask)[:, -1:],
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        logits = _output_value(outputs, "logits", 0)
        past = _output_value(outputs, "past_key_values", 1)
        if logits is None or past is None:
            raise _CacheUnavailable("cache disappeared during decoding")
        next_ids = _next_token(logits)

    ids = torch.stack(generated, dim=1)
    mask = torch.stack(generated_mask, dim=1)
    return ids, mask


def _generate_uncached(
    model: Any,
    prefix_inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    stop_ids: Sequence[int],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    embedding_getter = getattr(model, "get_input_embeddings", None)
    if not callable(embedding_getter):
        raise ValueError("uncached generation requires model.get_input_embeddings()")
    embedding = embedding_getter()
    if embedding is None:
        raise ValueError("model.get_input_embeddings() returned None")

    batch_size = prefix_inputs_embeds.shape[0]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=prefix_inputs_embeds.device)
    generated: list[torch.Tensor] = []
    generated_mask: list[torch.Tensor] = []

    for _ in range(max_new_tokens):
        if generated:
            ids = torch.stack(generated, dim=1)
            suffix_embeds = embedding(ids)
            inputs_embeds = torch.cat((prefix_inputs_embeds, suffix_embeds), dim=1)
            suffix_mask = torch.stack(generated_mask, dim=1)
            full_mask = torch.cat((attention_mask, suffix_mask), dim=1)
            indices = None
        else:
            inputs_embeds = prefix_inputs_embeds
            full_mask = attention_mask
            indices = _last_active_indices(attention_mask)

        outputs = _model_call(
            model,
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            position_ids=_position_ids(full_mask),
            use_cache=False,
            return_dict=True,
        )
        logits = _output_value(outputs, "logits", 0)
        if logits is None:
            raise ValueError("model output does not contain logits")
        next_ids = _next_token(logits, indices)
        active = ~finished
        next_ids = torch.where(active, next_ids, torch.full_like(next_ids, pad_id))
        generated.append(next_ids)
        generated_mask.append(active.to(dtype=attention_mask.dtype))
        if stop_ids:
            finished |= active & _matches_stop(next_ids, stop_ids)
            if bool(finished.all()):
                break

    return torch.stack(generated, dim=1), torch.stack(generated_mask, dim=1)


def greedy_autoregressive_generate(
    model: Any,
    prefix_inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_id: int | Iterable[int] | None,
    pad_id: int | None,
    tokenizer: Any | None = None,
    skip_special_tokens: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Greedily generate continuations from prefix embeddings.

    This performs one model call per decode step (or a full-prefix fallback);
    it never reads target tokens or uses teacher-forced logits.

    ``eos_id`` accepts several ids so a caller can stop on the chat-format turn
    terminator and the tokenizer EOS at once, as the vendor script does. Pass
    ``stop_token_ids(tokenizer)`` rather than ``tokenizer.eos_token_id``.
    """
    if prefix_inputs_embeds.ndim != 3:
        raise ValueError("prefix_inputs_embeds must have shape [batch, length, hidden]")
    if attention_mask.shape != prefix_inputs_embeds.shape[:2]:
        raise ValueError("attention_mask must match the first two embedding dimensions")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    stop_ids = _normalize_stop_ids(eos_id)
    if pad_id is None:
        pad_id = stop_ids[0] if stop_ids else 0
    attention_mask = attention_mask.to(device=prefix_inputs_embeds.device)
    batch_size = prefix_inputs_embeds.shape[0]

    if max_new_tokens == 0:
        ids = torch.empty(
            (batch_size, 0), dtype=torch.long, device=prefix_inputs_embeds.device
        )
        generated_mask = torch.empty_like(ids, dtype=attention_mask.dtype)
        cache_used = False
    else:
        was_training = bool(getattr(model, "training", False))
        if hasattr(model, "eval"):
            model.eval()
        try:
            with torch.inference_mode():
                if use_cache:
                    try:
                        ids, generated_mask = _generate_cached(
                            model,
                            prefix_inputs_embeds,
                            attention_mask,
                            max_new_tokens,
                            stop_ids,
                            pad_id,
                        )
                        cache_used = True
                    except (
                        _CacheUnavailable,
                        AttributeError,
                        NotImplementedError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ):
                        ids, generated_mask = _generate_uncached(
                            model,
                            prefix_inputs_embeds,
                            attention_mask,
                            max_new_tokens,
                            stop_ids,
                            pad_id,
                        )
                        cache_used = False
                else:
                    ids, generated_mask = _generate_uncached(
                        model,
                        prefix_inputs_embeds,
                        attention_mask,
                        max_new_tokens,
                        stop_ids,
                        pad_id,
                    )
                    cache_used = False
        finally:
            if was_training and hasattr(model, "train"):
                model.train()

    lengths = generated_mask.long().sum(dim=1)
    eos_reached = (
        _matches_stop(ids, stop_ids).any(dim=1)
        if stop_ids
        else torch.zeros(batch_size, dtype=torch.bool, device=ids.device)
    )
    result: dict[str, Any] = {
        "generated_ids": ids,
        "generated_attention_mask": generated_mask,
        "generated_lengths": lengths,
        "eos_reached": eos_reached,
        "cache_used": cache_used,
    }
    if tokenizer is not None:
        texts, trimmed_ids = decode_generated_ids(
            tokenizer,
            ids,
            eos_id=stop_ids,
            pad_id=pad_id,
            skip_special_tokens=skip_special_tokens,
        )
        result["generated_text"] = texts
        result["trimmed_generated_ids"] = trimmed_ids
    return result


greedy_generate_from_inputs_embeds = greedy_autoregressive_generate
greedy_generate = greedy_autoregressive_generate


def _stable_value(value: Any) -> str:
    if isinstance(value, Mapping):
        pieces = (
            f"{_stable_value(key)}:{_stable_value(item)}"
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
        return "{" + ",".join(pieces) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_value(item) for item in value) + "]"
    return str(value)


def _tokens(
    value: str | Sequence[int],
    tokenizer: Any | None,
    ignored_token_ids: set[int],
) -> list[Any]:
    if not isinstance(value, str):
        return [int(token) for token in value if int(token) not in ignored_token_ids]
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            encoded = tokenizer.encode(value, add_special_tokens=False)
        except TypeError:
            encoded = tokenizer.encode(value)
        return [int(token) for token in encoded if int(token) not in ignored_token_ids]
    return _TOKEN_RE.findall(value)


def _overlap_counts(predicted: Iterable[Any], reference: Iterable[Any]) -> tuple[int, int, int]:
    predicted_counter = Counter(predicted)
    reference_counter = Counter(reference)
    true_positive = sum((predicted_counter & reference_counter).values())
    return true_positive, sum(predicted_counter.values()), sum(reference_counter.values())


def generation_rank_quota(max_examples: int, rank: int, world_size: int) -> int:
    """How many greedy examples this rank should generate.

    Generation used to run only on rank 0. The other ranks finished the NLL
    loop and blocked in the metrics all-reduce, and a 16K greedy decode blew
    past the NCCL watchdog. Splitting the quota keeps every rank busy for the
    same amount of work, and ``NPROC_PER_NODE=1`` is the ``world_size=1`` case
    of the same function (no collective at all).
    """
    if isinstance(max_examples, bool) or not isinstance(max_examples, int):
        raise TypeError(f"max_examples must be an int, got {max_examples!r}")
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        raise ValueError(f"rank must be a non-negative int, got {rank!r}")
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size!r}")
    if rank >= world_size:
        raise ValueError(f"rank {rank} is outside world_size {world_size}")
    if max_examples == 0 or world_size == 1:
        return int(max_examples)
    base, remainder = divmod(max_examples, world_size)
    return base + (1 if rank < remainder else 0)


def _prf(true_positive: float, predicted: float, reference: float) -> tuple[float, float, float]:
    """Precision/recall/F1, reporting an empty denominator as 0.0.

    An empty denominator means the metric is undefined, not perfect. Returning
    1.0 there (the previous behaviour) made a reference that failed to parse
    report ``argument_key_f1 = 1.000``, which reads as success. Callers that
    need to tell "undefined" from "wrong" must consult the paired
    ``*_denominator`` field that :func:`aggregate_behavior_metrics` emits.
    """
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / reference if reference else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score_behavior_prediction(
    prediction: str,
    reference: str,
    *,
    prediction_ids: Sequence[int] | None = None,
    reference_ids: Sequence[int] | None = None,
    tokenizer: Any | None = None,
    eos_id: int | Iterable[int] | None = None,
    pad_id: int | None = None,
    action_prefix_length: int = 32,
) -> dict[str, Any]:
    """Score one generated action and retain sufficient statistics to pool it.

    ``prediction`` and ``reference`` must have been produced by the same
    trimming and decoding path, otherwise structural metrics compare a
    stripped string against an intact one and are structurally zero. Use
    :func:`decode_generated_ids` for both sides.
    """
    pred_parse = _parse_tool_calls_with_validity(prediction)
    ref_parse = _parse_tool_calls_with_validity(reference)
    tool_expected = bool(ref_parse.calls)
    pred_names = [call["name"] for call in pred_parse.calls]
    ref_names = [call["name"] for call in ref_parse.calls]
    tool_name_exact = float(pred_names == ref_names) if tool_expected else 0.0
    tool_call_validity = float(pred_parse.valid and bool(pred_parse.calls)) if tool_expected else 0.0

    key_tp = key_pred = key_ref = 0
    value_tp = value_pred = value_ref = 0
    for index, ref_call in enumerate(ref_parse.calls):
        ref_args = ref_call["arguments"]
        pred_args = pred_parse.calls[index]["arguments"] if index < len(pred_parse.calls) else {}
        pred_keys = set(pred_args)
        ref_keys = set(ref_args)
        key_tp += len(pred_keys & ref_keys)
        key_pred += len(pred_keys)
        key_ref += len(ref_keys)
        value_pred += len(pred_args)
        value_ref += len(ref_args)
        value_tp += sum(
            _stable_value(pred_args[key]) == _stable_value(ref_args[key])
            for key in pred_keys & ref_keys
        )
    for extra_call in pred_parse.calls[len(ref_parse.calls) :]:
        extra_count = len(extra_call["arguments"])
        key_pred += extra_count
        value_pred += extra_count

    key_precision, key_recall, key_f1 = _prf(key_tp, key_pred, key_ref)
    value_precision, value_recall, value_f1 = _prf(value_tp, value_pred, value_ref)
    prefix_size = min(max(action_prefix_length, 0), len(reference))
    prefix_correct = float(prediction[:prefix_size] == reference[:prefix_size])
    exact = float(prediction == reference)

    ignored = {token for token in (pad_id,) if token is not None}
    pred_token_source: str | Sequence[int] = (
        prediction_ids if prediction_ids is not None else prediction
    )
    ref_token_source: str | Sequence[int] = reference_ids if reference_ids is not None else reference
    pred_tokens = _tokens(pred_token_source, tokenizer, ignored)
    ref_tokens = _tokens(ref_token_source, tokenizer, ignored)
    token_tp, token_pred, token_ref = _overlap_counts(pred_tokens, ref_tokens)
    token_precision, token_recall, token_f1 = _prf(token_tp, token_pred, token_ref)

    stop_ids = set(_normalize_stop_ids(eos_id))
    pred_has_eos = bool(
        stop_ids
        and prediction_ids is not None
        and any(int(token) in stop_ids for token in prediction_ids)
    )
    eos_reference_known = bool(stop_ids) and reference_ids is not None
    ref_has_eos = bool(
        eos_reference_known and any(int(token) in stop_ids for token in reference_ids)
    )
    eos_accuracy = float(pred_has_eos == ref_has_eos) if eos_reference_known else 0.0
    generated_length = len(pred_tokens)
    reference_length = len(ref_tokens)

    return {
        "tool_expected": tool_expected,
        "tool_name_exact": tool_name_exact,
        "tool_name_accuracy": tool_name_exact,
        "tool_call_validity": tool_call_validity,
        "argument_key_precision": key_precision,
        "argument_key_recall": key_recall,
        "argument_key_f1": key_f1,
        "argument_value_precision": value_precision,
        "argument_value_recall": value_recall,
        "argument_value_f1": value_f1,
        "action_prefix_accuracy": prefix_correct,
        "exact_match": exact,
        "action_exact_match": exact,
        "token_precision": token_precision,
        "token_recall": token_recall,
        "token_f1": token_f1,
        "eos_reached": float(pred_has_eos),
        "eos_expected": float(ref_has_eos),
        "eos_reference_known": eos_reference_known,
        "eos_accuracy": eos_accuracy,
        "generated_length": generated_length,
        "reference_length": reference_length,
        "length_exact": float(generated_length == reference_length),
        "length_abs_error": abs(generated_length - reference_length),
        "_counts": {
            "argument_key": (key_tp, key_pred, key_ref),
            "argument_value": (value_tp, value_pred, value_ref),
            "token": (token_tp, token_pred, token_ref),
        },
    }


score_prediction = score_behavior_prediction


def aggregate_behavior_metrics(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pool example scores and expose a denominator for every aggregate."""
    number = len(scores)
    tool_number = sum(bool(score.get("tool_expected")) for score in scores)
    numerators: dict[str, float] = {}
    denominators: dict[str, float] = {}
    metrics: dict[str, Any] = {
        "num_examples": number,
        "num_tool_examples": tool_number,
    }

    accuracy_specs = {
        "tool_name_exact": tool_number,
        "tool_call_validity": tool_number,
        "action_prefix_accuracy": number,
        "exact_match": number,
        "eos_reached": number,
        "length_exact": number,
    }
    for name, denominator in accuracy_specs.items():
        eligible = (
            [score for score in scores if score.get("tool_expected")]
            if name in {"tool_name_exact", "tool_call_validity"}
            else scores
        )
        numerator = float(sum(float(score.get(name, 0.0)) for score in eligible))
        metrics[name] = numerator / denominator if denominator else 0.0
        numerators[name] = numerator
        denominators[name] = float(denominator)

    eos_known = [score for score in scores if score.get("eos_reference_known")]
    eos_correct = float(sum(float(score.get("eos_accuracy", 0.0)) for score in eos_known))
    metrics["eos_accuracy"] = eos_correct / len(eos_known) if eos_known else 0.0
    numerators["eos_accuracy"] = eos_correct
    denominators["eos_accuracy"] = float(len(eos_known))

    for family in ("argument_key", "argument_value", "token"):
        true_positive = predicted = reference = 0.0
        for score in scores:
            counts = score.get("_counts", {}).get(family, (0, 0, 0))
            true_positive += float(counts[0])
            predicted += float(counts[1])
            reference += float(counts[2])
        precision, recall, f1 = _prf(true_positive, predicted, reference)
        metrics[f"{family}_precision"] = precision
        metrics[f"{family}_recall"] = recall
        metrics[f"{family}_f1"] = f1
        numerators[f"{family}_precision"] = true_positive
        denominators[f"{family}_precision"] = predicted
        numerators[f"{family}_recall"] = true_positive
        denominators[f"{family}_recall"] = reference
        # F1 has no independent sample denominator; expose its component sum.
        numerators[f"{family}_f1"] = 2.0 * true_positive
        denominators[f"{family}_f1"] = predicted + reference

    for name in ("generated_length", "reference_length", "length_abs_error"):
        numerator = float(sum(float(score.get(name, 0.0)) for score in scores))
        metrics[f"mean_{name}"] = numerator / number if number else 0.0
        numerators[f"mean_{name}"] = numerator
        denominators[f"mean_{name}"] = float(number)

    # Compatibility names used by the base trainer and flat denominator fields make
    # logging systems that cannot retain nested mappings equally useful.
    metrics["tool_name_accuracy"] = metrics["tool_name_exact"]
    metrics["action_exact_match"] = metrics["exact_match"]
    metrics["length_exact_accuracy"] = metrics["length_exact"]
    for alias, source in (
        ("tool_name_accuracy", "tool_name_exact"),
        ("action_exact_match", "exact_match"),
        ("length_exact_accuracy", "length_exact"),
    ):
        numerators[alias] = numerators[source]
        denominators[alias] = denominators[source]
    metrics["numerators"] = numerators
    metrics["denominators"] = denominators
    for name in numerators:
        metrics[f"{name}_numerator"] = numerators[name]
        metrics[f"{name}_denominator"] = denominators[name]
    return metrics


aggregate_metrics = aggregate_behavior_metrics


def evaluate_behavior_generation(
    model: Any,
    tokenizer: Any,
    prefix_inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    reference_ids: torch.Tensor | Sequence[Sequence[int]] | None = None,
    reference_texts: Sequence[str] | None = None,
    max_new_tokens: int,
    eos_id: int | Iterable[int] | None = None,
    pad_id: int | None = None,
    action_prefix_length: int = 32,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate a batch and return IDs, decoded text, scores, and aggregates."""
    if eos_id is None:
        eos_id = stop_token_ids(tokenizer)
    if pad_id is None:
        pad_id = getattr(tokenizer, "pad_token_id", None)

    generation = greedy_autoregressive_generate(
        model,
        prefix_inputs_embeds,
        attention_mask,
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
        pad_id=pad_id,
        tokenizer=tokenizer,
        skip_special_tokens=False,
        use_cache=use_cache,
    )
    if reference_ids is None and reference_texts is None:
        raise ValueError("reference_ids or reference_texts is required")

    reference_rows: list[list[int]] | None = None
    if reference_ids is not None:
        raw_rows = (
            reference_ids.detach().cpu().tolist()
            if torch.is_tensor(reference_ids)
            else reference_ids
        )
        # Identical trimming and decoding to the prediction side. Anything
        # after the turn terminator (the chat format adds a newline) is dropped
        # from both sides, so a byte-perfect generation matches exactly.
        decoded_references, reference_rows = decode_generated_ids(
            tokenizer,
            raw_rows,
            eos_id=eos_id,
            pad_id=pad_id,
            skip_special_tokens=False,
        )
        if reference_texts is None:
            reference_texts = decoded_references

    assert reference_texts is not None
    if len(reference_texts) != prefix_inputs_embeds.shape[0]:
        raise ValueError("reference batch size does not match prefix batch size")
    if reference_rows is not None and len(reference_rows) != len(reference_texts):
        raise ValueError("reference_ids and reference_texts have different batch sizes")

    scores = []
    predicted_rows = generation["trimmed_generated_ids"]
    for index, (prediction, reference) in enumerate(
        zip(generation["generated_text"], reference_texts)
    ):
        scores.append(
            score_behavior_prediction(
                prediction,
                reference,
                prediction_ids=predicted_rows[index],
                reference_ids=reference_rows[index] if reference_rows is not None else None,
                tokenizer=tokenizer,
                eos_id=eos_id,
                pad_id=pad_id,
                action_prefix_length=action_prefix_length,
            )
        )

    generation["example_scores"] = scores
    generation["metrics"] = aggregate_behavior_metrics(scores)
    return generation


evaluate_generation = evaluate_behavior_generation


__all__ = [
    "aggregate_behavior_metrics",
    "aggregate_metrics",
    "decode_generated_ids",
    "evaluate_behavior_generation",
    "evaluate_generation",
    "generation_rank_quota",
    "greedy_autoregressive_generate",
    "greedy_generate",
    "greedy_generate_from_inputs_embeds",
    "parse_action",
    "parse_minicpm_tool_calls",
    "parse_tool_calls_from_text",
    "resolve_turn_end_token_id",
    "score_behavior_prediction",
    "score_prediction",
    "stop_token_ids",
]
