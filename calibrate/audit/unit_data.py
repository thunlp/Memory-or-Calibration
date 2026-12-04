"""Causal text-Unit construction, rendering, and deterministic cache support.

This changes the sampling boundary used by the base trainer
(``phase0.train_memory``, not included in this release).  A :class:`TextUnit`
is closed by exactly one assistant message.  Its inputs are every human or
environment message observed after the previous assistant message and before
the closing assistant message.  The assistant message is represented by one
``model_output`` event and zero or more ``tool_action`` events.  Consequently,
a tool result that follows an assistant action is an
``environment_observation`` in the *next* Unit; it can never leak into the
action that caused it.

The rendering code preserves those boundaries.  Old and recent context are
contiguous collections of complete Units, and the target Unit's complete
pending-input block is always in recent context.  A message, completed Unit,
or target is never token-truncated.  Token budgets are upper bounds, not
requested output lengths; a candidate that cannot fit its mandatory pending
input or complete target is rejected.

Cache schema v4 is deliberately fail-closed.  It records the exact sample
order, SHA-256 fingerprints, trajectory-level splits, Unit IDs, actual token
counts, dropped-prefix information, and tool metadata.  Validation checks both
configuration identity and structural invariants before a Dataset exposes any
sample.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import torch
from torch.utils.data import Dataset

try:
    # These helpers are intentionally imported rather than changing the base trainer.
    from phase0.train_memory import (
        flatten_content,
        normalize_messages,
        normalize_tool_calls,
        parse_tool_calls_from_text,
        split_instance_ids,
        stable_sample_seed,
        tokenizer_fingerprint,
    )
except (ImportError, ModuleNotFoundError):
    # Keep this data module importable in lightweight environments where
    # the base trainer's optional training dependencies (for example transformers) are
    # absent.  The fallbacks have the same stable behavior.
    def flatten_content(content: Any) -> str:
        """Return a deterministic text representation of message content."""

        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", item.get("content", ""))))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return str(content)

    def normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
        """Normalize OpenAI-style and flat tool-call records."""

        normalized: list[dict[str, Any]] = []
        for tool_call in tool_calls or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function", tool_call)
            if not isinstance(function, dict) or not function.get("name"):
                continue
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"arguments": arguments}
            if not isinstance(arguments, dict):
                arguments = {"arguments": arguments}
            normalized.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(function["name"]),
                        "arguments": arguments,
                    },
                }
            )
        return normalized

    def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize messages to the chat-template representation."""

        normalized: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            if role in {"tool", "environment", "developer"}:
                role = "user"
            content = flatten_content(message.get("content", ""))
            tool_calls = normalize_tool_calls(message.get("tool_calls"))
            action = message.get("action")
            if role == "assistant" and action and not tool_calls:
                content = "\n".join(part for part in (content, str(action)) if part)
            item: dict[str, Any] = {
                "role": role,
                "content": content,
                "reasoning_content": "",
            }
            if tool_calls:
                item["tool_calls"] = tool_calls
            normalized.append(item)
        return normalized

    def parse_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
        """Return no fallback calls when the base trainer's XML parser is unavailable."""

        del text
        return []

    def stable_sample_seed(seed: int, split: str, instance_id: str) -> int:
        """Derive a process-independent unsigned 64-bit seed with SHA-256."""

        digest = hashlib.sha256(f"{seed}\0{split}\0{instance_id}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False)

    def split_instance_ids(
        instance_ids: list[str],
        seed: int,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
    ) -> dict[str, list[str]]:
        """Split whole trajectory IDs deterministically and without leakage."""

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train/val/test ratios must sum to 1.0")
        ids = sorted(instance_ids)
        random.Random(seed).shuffle(ids)
        if len(ids) < 3:
            raise ValueError(f"need at least 3 trajectories for split, got {len(ids)}")
        n_train = max(1, int(round(len(ids) * train_ratio)))
        n_val = max(1, int(round(len(ids) * val_ratio)))
        if n_train + n_val >= len(ids):
            n_train = max(1, len(ids) - 2)
            n_val = 1
        return {
            "train": ids[:n_train],
            "val": ids[n_train : n_train + n_val],
            "test": ids[n_train + n_val :],
        }

    def tokenizer_fingerprint(tokenizer: Any) -> str:
        """Fingerprint tokenizer settings that affect cached token IDs."""

        payload = {
            "name_or_path": getattr(tokenizer, "name_or_path", ""),
            "vocab_size": int(getattr(tokenizer, "vocab_size", -1)),
            "chat_template": getattr(tokenizer, "chat_template", None) or "",
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        }
        return _sha256_json(payload)


CACHE_SCHEMA_VERSION = 4
"""Version of the serialized text-unit cache schema."""


def attach_external_chat_template(tokenizer: Any, model_path: str | Path) -> Any:
    """Attach the frozen sibling ``chat_template.jinja``.

    Transformers 4.46.3 does not load that file by itself. G0 attaches it
    before computing the tokenizer fingerprint; without it the fingerprint is
    not ``16818ab...`` and Unit rendering fails.
    """

    template_path = Path(model_path) / "chat_template.jinja"
    if template_path.is_file():
        tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    return tokenizer

SPLIT_NAMES = ("train", "val", "test")
"""Canonical split names and ordering used in fingerprints."""

EventType = Literal[
    "human_input",
    "environment_observation",
    "model_output",
    "tool_action",
]
EVENT_TYPES: tuple[EventType, ...] = (
    "human_input",
    "environment_observation",
    "model_output",
    "tool_action",
)

REASONING_MODES = ("drop", "include")
"""How an assistant ``reasoning_content`` block is treated when rendering."""

SPLIT_GROUPS = ("file", "query_id")
"""Granularity that trajectory-level splits must keep isolated."""


def _canonical_json(value: Any) -> str:
    """Serialize JSON-compatible metadata in a stable, whitespace-free form."""

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _sha256_json(value: Any) -> str:
    """Return a lowercase SHA-256 digest of canonical JSON."""

    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _as_token_list(value: Any) -> list[int]:
    """Convert common tokenizer outputs to a plain list of integer token IDs."""

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("tokenizer returned a batched result for one input")
        value = value[0]
    return [int(token_id) for token_id in value]


@dataclass(frozen=True)
class TextEvent:
    """One explicitly typed causal event derived from a source message.

    ``message_index`` always refers to the original linear trajectory.  A
    single assistant message may produce both a ``model_output`` event and
    multiple ``tool_action`` events while remaining one renderable message.
    ``tool_name``, ``tool_arguments``, and ``tool_call_id`` are populated for
    tool actions and, when available, tool-result observations.
    """

    event_type: EventType
    message_index: int
    role: str
    content: str
    tool_name: str = ""
    tool_arguments: Mapping[str, Any] | None = None
    tool_call_id: str = ""

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported TextEvent type: {self.event_type!r}")
        if self.message_index < 0:
            raise ValueError("message_index must be non-negative")

    @property
    def type(self) -> EventType:
        """Compatibility alias for the explicit event type."""

        return self.event_type

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible cache representation."""

        return {
            "type": self.event_type,
            "message_index": self.message_index,
            "role": self.role,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_arguments": dict(self.tool_arguments or {}),
            "tool_call_id": self.tool_call_id,
        }


@dataclass(frozen=True)
class TextUnit:
    """A causal input block followed by one assistant model turn.

    Inputs contain only ``human_input`` and ``environment_observation`` events.
    Outputs contain one ``model_output`` event and any ``tool_action`` events
    encoded by the same assistant message.  ``input_messages`` and
    ``output_messages`` preserve complete normalized message boundaries for
    chat-template rendering.
    """

    unit_id: str
    instance_id: str
    ordinal: int
    input_events: tuple[TextEvent, ...]
    output_events: tuple[TextEvent, ...]
    input_messages: tuple[dict[str, Any], ...]
    output_messages: tuple[dict[str, Any], ...]
    assistant_message_index: int

    def __post_init__(self) -> None:
        if self.ordinal < 0 or self.assistant_message_index < 0:
            raise ValueError("Unit indices must be non-negative")
        if len(self.output_messages) != 1:
            raise ValueError("a TextUnit must close with exactly one assistant message")
        if any(event.type not in {"human_input", "environment_observation"} for event in self.input_events):
            raise ValueError("TextUnit inputs contain a non-input event")
        if any(event.type not in {"model_output", "tool_action"} for event in self.output_events):
            raise ValueError("TextUnit outputs contain a non-output event")
        model_outputs = sum(event.type == "model_output" for event in self.output_events)
        if model_outputs != 1:
            raise ValueError("a TextUnit must contain exactly one model_output event")
        if any(event.message_index >= self.assistant_message_index for event in self.input_events):
            raise ValueError("TextUnit input does not causally precede its model output")

    @property
    def inputs(self) -> tuple[TextEvent, ...]:
        """Short alias for :attr:`input_events`."""

        return self.input_events

    @property
    def outputs(self) -> tuple[TextEvent, ...]:
        """Short alias for :attr:`output_events`."""

        return self.output_events

    @property
    def tool_actions(self) -> tuple[TextEvent, ...]:
        """Tool actions emitted by this Unit's assistant message."""

        return tuple(event for event in self.output_events if event.type == "tool_action")

    def all_messages(self) -> list[dict[str, Any]]:
        """Return complete input and output messages in causal order."""

        return [*self.input_messages, *self.output_messages]

    def to_dict(self) -> dict[str, Any]:
        """Return the Unit metadata stored alongside a cache sample."""

        return {
            "unit_id": self.unit_id,
            "instance_id": self.instance_id,
            "ordinal": self.ordinal,
            "assistant_message_index": self.assistant_message_index,
            "input_events": [event.to_dict() for event in self.input_events],
            "output_events": [event.to_dict() for event in self.output_events],
        }


@dataclass(frozen=True)
class UnitizedTrajectory:
    """Completed Units plus any unconsumed trailing trajectory input.

    Trailing input has no assistant output and therefore is intentionally not a
    ``TextUnit`` or a training target.  Keeping it explicit prevents accidental
    reassignment to the preceding assistant turn.
    """

    instance_id: str
    units: tuple[TextUnit, ...]
    trailing_input_events: tuple[TextEvent, ...]
    trailing_input_messages: tuple[dict[str, Any], ...]


def _input_event(
    message: Mapping[str, Any],
    message_index: int,
    *,
    follows_tool_action: bool = False,
) -> TextEvent:
    """Classify one non-assistant message without losing tool-result identity."""

    role = str(message.get("role") or "user")
    marker = str(
        message.get("event_type")
        or message.get("source_type")
        or message.get("type")
        or message.get("kind")
        or ""
    )
    explicitly_human = marker in {"human_input", "human", "user_input"}
    is_environment = (
        role in {"tool", "environment", "system", "developer"}
        or marker in {"tool_result", "environment", "observation"}
        or bool(message.get("tool_call_id"))
        # The base trainer's ``swe_history_v1`` converted tool results to role=user.  Only
        # infer that legacy representation after an actual tool action; an
        # ordinary user turn after a text-only assistant remains human input.
        or (role == "user" and follows_tool_action and not explicitly_human)
    )
    event_type: EventType = "environment_observation" if is_environment else "human_input"
    return TextEvent(
        event_type=event_type,
        message_index=message_index,
        role=role,
        content=flatten_content(message.get("content", "")),
        tool_name=str(message.get("name") or message.get("tool_name") or ""),
        tool_arguments={},
        tool_call_id=str(message.get("tool_call_id") or ""),
    )


def _reasoning_text(message: Mapping[str, Any]) -> str:
    """Return an assistant message's separate reasoning block, if present."""

    return flatten_content(
        message.get("reasoning_content", message.get("reasoning", "")) or ""
    ).strip()


def _apply_reasoning_mode(
    message: Mapping[str, Any],
    normalized: dict[str, Any],
    reasoning_mode: str,
) -> dict[str, Any]:
    """Fold ``reasoning_content`` into the rendered assistant text when asked.

    The original cache builds dropped reasoning, so ``drop`` must stay the default
    to keep previously reported results comparable.
    """

    if reasoning_mode != "include":
        return normalized
    reasoning = _reasoning_text(message)
    if not reasoning:
        return normalized
    merged = dict(normalized)
    body = str(merged.get("content") or "")
    merged["content"] = "\n".join(part for part in (reasoning, body) if part)
    return merged


def _output_events(
    message: Mapping[str, Any],
    message_index: int,
    *,
    reasoning_mode: str = "drop",
) -> tuple[TextEvent, ...]:
    """Expand one assistant message into a model output and tool actions."""

    content = flatten_content(message.get("content", ""))
    if reasoning_mode == "include":
        reasoning = _reasoning_text(message)
        content = "\n".join(part for part in (reasoning, content) if part)
    events: list[TextEvent] = [
        TextEvent(
            event_type="model_output",
            message_index=message_index,
            role="assistant",
            content=content,
        )
    ]
    calls = normalize_tool_calls(message.get("tool_calls"))
    if not calls and message.get("action"):
        parsed = parse_tool_calls_from_text(str(message["action"]))
        calls = [
            {
                "type": "function",
                "function": {
                    "name": call.get("name", ""),
                    "arguments": call.get("arguments") or {},
                },
            }
            for call in parsed
            if call.get("name")
        ]
        if not calls:
            calls = [
                {
                    "type": "function",
                    "function": {
                        "name": str(message.get("tool_name") or ""),
                        "arguments": {"raw_action": str(message["action"])},
                    },
                }
            ]
    raw_calls = list(message.get("tool_calls") or [])
    for call_index, call in enumerate(calls):
        function = call["function"]
        raw_call = raw_calls[call_index] if call_index < len(raw_calls) else {}
        events.append(
            TextEvent(
                event_type="tool_action",
                message_index=message_index,
                role="assistant",
                content="",
                tool_name=str(function.get("name") or ""),
                tool_arguments=dict(function.get("arguments") or {}),
                tool_call_id=str(raw_call.get("id") or ""),
            )
        )
    return tuple(events)


def unitize_messages(
    messages: Sequence[Mapping[str, Any]],
    instance_id: str = "trajectory",
    *,
    reasoning_mode: str = "drop",
) -> UnitizedTrajectory:
    """Convert a linear message history into causal :class:`TextUnit` objects.

    Every assistant message closes the pending input accumulated since the
    prior assistant.  In particular, a ``role=tool`` result following an
    assistant remains pending until the next assistant and cannot be attached
    to the assistant that requested the tool.  Consecutive assistant messages
    are represented as Units with an empty input block rather than being
    silently merged.
    """

    pending_events: list[TextEvent] = []
    pending_messages: list[dict[str, Any]] = []
    units: list[TextUnit] = []
    awaiting_legacy_tool_result = False
    for message_index, raw_message in enumerate(messages):
        if not isinstance(raw_message, Mapping):
            raise TypeError(f"message {message_index} is not a mapping")
        message = dict(raw_message)
        role = str(message.get("role") or "user")
        normalized = normalize_messages([message])[0]
        if role != "assistant":
            pending_events.append(
                _input_event(
                    message,
                    message_index,
                    follows_tool_action=awaiting_legacy_tool_result,
                )
            )
            pending_messages.append(normalized)
            continue

        ordinal = len(units)
        unit_id = f"{instance_id}:u{ordinal:06d}"
        output_events = _output_events(
            message, message_index, reasoning_mode=reasoning_mode
        )
        units.append(
            TextUnit(
                unit_id=unit_id,
                instance_id=instance_id,
                ordinal=ordinal,
                input_events=tuple(pending_events),
                output_events=output_events,
                input_messages=tuple(pending_messages),
                output_messages=(
                    _apply_reasoning_mode(message, normalized, reasoning_mode),
                ),
                assistant_message_index=message_index,
            )
        )
        pending_events = []
        pending_messages = []
        awaiting_legacy_tool_result = any(
            event.type == "tool_action" for event in output_events
        )
    return UnitizedTrajectory(
        instance_id=instance_id,
        units=tuple(units),
        trailing_input_events=tuple(pending_events),
        trailing_input_messages=tuple(pending_messages),
    )


def messages_to_text_units(
    messages: Sequence[Mapping[str, Any]],
    instance_id: str = "trajectory",
    *,
    reasoning_mode: str = "drop",
) -> list[TextUnit]:
    """Return completed causal Units from a linear history.

    Use :func:`unitize_messages` when trailing input without a subsequent
    assistant must also be inspected.
    """

    return list(
        unitize_messages(messages, instance_id, reasoning_mode=reasoning_mode).units
    )


messages_to_units = messages_to_text_units
"""Concise compatibility alias for :func:`messages_to_text_units`."""


def _render_messages(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    """Render complete messages without truncation."""

    normalized = normalize_messages([dict(message) for message in messages])
    if not normalized and not add_generation_prompt:
        return []
    try:
        rendered = tokenizer.apply_chat_template(
            normalized,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
        return _as_token_list(rendered)
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            normalized,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
        return _as_token_list(rendered)
    except (AttributeError, NotImplementedError):
        text = "".join(
            f"<{message['role']}>\n{message.get('content', '')}\n"
            for message in normalized
        )
        if add_generation_prompt:
            text += "<assistant>\n"
        return _as_token_list(tokenizer(text, add_special_tokens=True))


def _render_complete_target(
    tokenizer: Any,
    recent_messages: Sequence[Mapping[str, Any]],
    output_message: Mapping[str, Any],
) -> tuple[list[int], list[int]]:
    """Render prompt and exact assistant suffix, rejecting template mismatch."""

    prompt_ids = _render_messages(
        tokenizer,
        recent_messages,
        add_generation_prompt=True,
    )
    normalized = normalize_messages(
        [dict(message) for message in recent_messages] + [dict(output_message)]
    )
    try:
        full = tokenizer.apply_chat_template(
            normalized,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    except TypeError:
        full = tokenizer.apply_chat_template(
            normalized,
            tokenize=True,
            add_generation_prompt=False,
        )
    except (AttributeError, NotImplementedError):
        output = normalize_messages([dict(output_message)])[0]
        target_text = flatten_content(output.get("content", ""))
        target_ids = _as_token_list(tokenizer(target_text, add_special_tokens=False))
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
            target_ids.append(int(eos_id))
        return prompt_ids, target_ids
    full_ids = _as_token_list(full)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("assistant rendering does not extend the generation prompt")
    return prompt_ids, full_ids[len(prompt_ids) :]


def _units_messages(units: Iterable[TextUnit]) -> list[dict[str, Any]]:
    """Flatten complete Units into complete messages."""

    messages: list[dict[str, Any]] = []
    for unit in units:
        messages.extend(unit.all_messages())
    return messages


def render_unit_windows(
    tokenizer: Any,
    units: Sequence[TextUnit],
    target_index: int,
    old_tokens: int,
    recent_tokens: int,
    target_tokens: int,
    memory_tokens: int = 0,
) -> dict[str, Any] | None:
    """Render one target with contiguous, Unit-aligned old/recent windows.

    The target Unit's full input block is mandatory recent context.  Complete
    preceding Units are greedily prepended to recent context from newest to
    oldest while the rendered prompt remains within ``recent_tokens``.  The
    immediately preceding remaining Units are then greedily prepended to the
    old window within ``old_tokens``.  Selection stops at the first Unit that
    does not fit, preserving a contiguous history rather than cherry-picking
    smaller old Units.

    Returns ``None`` when the mandatory target input, complete assistant target,
    or a non-positive budget makes the candidate unusable.  Returned token
    lists are variable length and never exceed their corresponding maxima.
    """

    if min(old_tokens, recent_tokens, target_tokens, memory_tokens) < 0:
        raise ValueError("token budgets must be non-negative")
    if target_index < 0 or target_index >= len(units):
        raise IndexError("target_index outside Units")
    target_unit = units[target_index]
    if len(target_unit.output_messages) != 1:
        raise ValueError("target Unit must contain one assistant message")

    recent_start = target_index
    pending_messages = list(target_unit.input_messages)
    recent_ids = _render_messages(
        tokenizer,
        pending_messages,
        add_generation_prompt=True,
    )
    if len(recent_ids) > recent_tokens:
        return None

    # Grow a contiguous suffix of completed Units immediately before target.
    for index in range(target_index - 1, -1, -1):
        candidate_messages = units[index].all_messages() + pending_messages
        candidate_ids = _render_messages(
            tokenizer,
            candidate_messages,
            add_generation_prompt=True,
        )
        if len(candidate_ids) > recent_tokens:
            break
        pending_messages = candidate_messages
        recent_ids = candidate_ids
        recent_start = index

    old_start = recent_start
    old_messages: list[dict[str, Any]] = []
    old_ids: list[int] = []
    for index in range(recent_start - 1, -1, -1):
        candidate_messages = units[index].all_messages() + old_messages
        candidate_ids = _render_messages(
            tokenizer,
            candidate_messages,
            add_generation_prompt=False,
        )
        if len(candidate_ids) > old_tokens:
            break
        old_messages = candidate_messages
        old_ids = candidate_ids
        old_start = index

    # Re-render together with the target so target IDs exactly match the chat
    # template's generation boundary.
    recent_ids, target_ids = _render_complete_target(
        tokenizer,
        pending_messages,
        target_unit.output_messages[0],
    )
    if (
        not old_ids
        or not target_ids
        or len(recent_ids) > recent_tokens
        or len(target_ids) > target_tokens
        or len(old_ids) > old_tokens
    ):
        return None

    dropped_units = list(units[:old_start])
    dropped_messages = _units_messages(dropped_units)
    dropped_ids = _render_messages(
        tokenizer,
        dropped_messages,
        add_generation_prompt=False,
    )
    old_unit_ids = [unit.unit_id for unit in units[old_start:recent_start]]
    recent_completed_unit_ids = [
        unit.unit_id for unit in units[recent_start:target_index]
    ]
    pending_message_indices = [
        event.message_index for event in target_unit.input_events
    ]
    retained_completed_units = list(units[old_start:target_index])
    full_raw_messages = _units_messages(retained_completed_units) + list(
        target_unit.input_messages
    )
    full_raw_ids = _render_messages(
        tokenizer,
        full_raw_messages,
        add_generation_prompt=True,
    )

    strict_budget = memory_tokens + recent_tokens
    budget_token_recent_ids = (
        full_raw_ids[-strict_budget:] if strict_budget > 0 else []
    )
    budget_unit_messages = list(target_unit.input_messages)
    budget_unit_recent_ids = _render_messages(
        tokenizer,
        budget_unit_messages,
        add_generation_prompt=True,
    )
    budget_unit_ids: list[str] = []
    if len(budget_unit_recent_ids) > strict_budget:
        return None
    for index in range(target_index - 1, old_start - 1, -1):
        candidate_messages = units[index].all_messages() + budget_unit_messages
        candidate_ids = _render_messages(
            tokenizer,
            candidate_messages,
            add_generation_prompt=True,
        )
        if len(candidate_ids) > strict_budget:
            break
        budget_unit_messages = candidate_messages
        budget_unit_recent_ids = candidate_ids
        budget_unit_ids.insert(0, units[index].unit_id)

    old_unit_token_ids = [
        _render_messages(
            tokenizer,
            unit.all_messages(),
            add_generation_prompt=False,
        )
        for unit in units[old_start:recent_start]
    ]
    return {
        "old_ids": old_ids,
        "recent_ids": recent_ids,
        "target_ids": target_ids,
        "full_raw_ids": full_raw_ids,
        "budget_token_recent_ids": budget_token_recent_ids,
        "budget_unit_recent_ids": budget_unit_recent_ids,
        "old_unit_token_ids": old_unit_token_ids,
        "actual_tokens": {
            "old": len(old_ids),
            "recent": len(recent_ids),
            "target": len(target_ids),
            "full_raw": len(full_raw_ids),
            "budget_token_recent": len(budget_token_recent_ids),
            "budget_unit_recent": len(budget_unit_recent_ids),
        },
        "unit_ids": {
            "old": old_unit_ids,
            "recent_completed": recent_completed_unit_ids,
            "pending": target_unit.unit_id,
            "target": target_unit.unit_id,
        },
        "old_unit_ids": old_unit_ids,
        "recent_unit_ids": recent_completed_unit_ids,
        "budget_unit_ids": budget_unit_ids,
        "target_unit_id": target_unit.unit_id,
        "pending_input": {
            "unit_id": target_unit.unit_id,
            "message_indices": pending_message_indices,
            "message_count": len(target_unit.input_messages),
            "event_types": [event.type for event in target_unit.input_events],
        },
        "dropped_prefix": {
            "unit_ids": [unit.unit_id for unit in dropped_units],
            "unit_count": len(dropped_units),
            "message_count": len(dropped_messages),
            "token_count": len(dropped_ids),
        },
    }


render_unit_aligned_windows = render_unit_windows
"""Descriptive alias for :func:`render_unit_windows`."""


def sample_ids_fingerprint(sample_ids: Mapping[str, Sequence[str]]) -> str:
    """Fingerprint split-ordered sample IDs with canonical SHA-256."""

    canonical = {split: list(sample_ids.get(split, [])) for split in SPLIT_NAMES}
    return _sha256_json(canonical)


def _get_arg(args: Any, name: str, default: Any = None) -> Any:
    """Read one configuration value from a Namespace, dataclass, or mapping."""

    if isinstance(args, Mapping):
        return args.get(name, default)
    return getattr(args, name, default)


def resolved_cache_seed(args: Any) -> int:
    """Return the cache seed, independent of the training seed when supplied."""

    cache_seed = _get_arg(args, "cache_seed", None)
    return int(_get_arg(args, "seed", 42) if cache_seed is None else cache_seed)


def _budget_config(args: Any) -> dict[str, int]:
    """Extract and validate all cache size limits."""

    config = {
        "old_tokens": int(_get_arg(args, "old_tokens", 2048)),
        "recent_tokens": int(_get_arg(args, "recent_tokens", 1024)),
        "memory_tokens": int(_get_arg(args, "memory_tokens", 256)),
        "target_tokens": int(_get_arg(args, "target_tokens", 256)),
        "max_samples": int(_get_arg(args, "max_samples", 2048)),
        "max_val_samples": int(_get_arg(args, "max_val_samples", 256)),
        "max_test_samples": int(_get_arg(args, "max_test_samples", 256)),
        "per_trajectory_cap": int(_get_arg(args, "per_trajectory_cap", 32)),
    }
    if any(value < 0 for value in config.values()):
        raise ValueError("cache budgets and limits must be non-negative")
    if config["per_trajectory_cap"] == 0:
        raise ValueError("per_trajectory_cap must be positive")
    return config


def _data_source_config(args: Any) -> dict[str, str]:
    """Resolve the non-default trajectory-source options.

    Only deviations from the original ``swe_history_v1`` behavior are
    returned so that schema-v4 caches built before ``agent_history_v2`` support
    keep validating against an unchanged fingerprint.
    """

    config: dict[str, str] = {}
    reasoning_mode = str(_get_arg(args, "reasoning_mode", "drop") or "drop")
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}")
    if reasoning_mode != "drop":
        config["reasoning_mode"] = reasoning_mode
    split_group = str(_get_arg(args, "split_group", "file") or "file")
    if split_group not in SPLIT_GROUPS:
        raise ValueError(f"split_group must be one of {SPLIT_GROUPS}")
    if split_group != "file":
        config["split_group"] = split_group
    if bool(_get_arg(args, "resolved_only", False)):
        config["resolved_only"] = "true"
    max_trajectories = int(_get_arg(args, "max_trajectories", 0) or 0)
    if max_trajectories < 0:
        raise ValueError("max_trajectories must be non-negative")
    if max_trajectories:
        config["max_trajectories"] = str(max_trajectories)
    return config


def _scan_trajectory_header(path: str, max_bytes: int = 16384) -> dict[str, Any]:
    """Read identity and outcome fields without parsing a whole trajectory.

    ``agent_history_v2`` writes ``query_id``, ``resolved`` and ``reward`` ahead
    of the very large ``messages`` array, so a bounded prefix avoids loading
    multi-megabyte files during split assignment and cache validation.
    """

    with open(path, "rb") as handle:
        prefix = handle.read(max_bytes)
    text = prefix.decode("utf-8", errors="ignore")
    header: dict[str, Any] = {}
    query = re.search(r'"(?:query_id|instance_id)"\s*:\s*"([^"]*)"', text)
    if query:
        header["query_id"] = query.group(1)
    resolved = re.search(r'"resolved"\s*:\s*(true|false|null)', text)
    if resolved:
        header["resolved"] = {"true": True, "false": False, "null": None}[resolved.group(1)]
    reward = re.search(r'"reward"\s*:\s*(null|-?[0-9.eE+]+)', text)
    if reward:
        raw = reward.group(1)
        header["reward"] = None if raw == "null" else float(raw)
    if "query_id" not in header or "resolved" not in header:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        header.setdefault(
            "query_id", str(payload.get("query_id") or payload.get("instance_id") or "")
        )
        header.setdefault("resolved", payload.get("resolved"))
        header.setdefault("reward", payload.get("reward"))
    return header


def _is_resolved(header: Mapping[str, Any]) -> bool:
    """Return whether a trajectory is a positive outcome.

    ``resolved`` is authoritative.  ``agent_history_v2`` eval dumps leave it
    null, in which case a positive ``reward`` is the only available signal.
    """

    resolved = header.get("resolved")
    if isinstance(resolved, bool):
        return resolved
    reward = header.get("reward")
    return reward is not None and float(reward) > 0.0


def _trajectory_files(args: Any) -> list[str]:
    """Resolve trajectory files and any resolved-instance filtering."""

    trajectory_glob = str(_get_arg(args, "trajectory_glob", ""))
    if not trajectory_glob:
        raise ValueError("trajectory_glob is required")
    files = sorted(glob.glob(trajectory_glob, recursive=True))
    files = [path for path in files if Path(path).name != "manifest.json"]
    manifest_path = str(_get_arg(args, "resolved_manifest", "") or "")
    if manifest_path:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        resolved_key = str(_get_arg(args, "resolved_key", "B_noplan"))
        section = manifest.get(resolved_key, manifest)
        has_allowlist = isinstance(section, Mapping) and "resolved_ids" in section
        if has_allowlist:
            resolved = {str(instance_id) for instance_id in section["resolved_ids"]}
            files = [path for path in files if Path(path).stem in resolved]
        elif not str(manifest.get("format", "")).startswith("agent_history_manifest_v2"):
            # Fail closed on unknown manifests; v2 manifests are run statistics
            # rather than an allowlist, so per-file outcome filtering is used.
            raise ValueError("resolved manifest does not contain resolved_ids")
    if bool(_get_arg(args, "resolved_only", False)):
        files = [path for path in files if _is_resolved(_scan_trajectory_header(path))]
    max_trajectories = int(_get_arg(args, "max_trajectories", 0) or 0)
    if max_trajectories and len(files) > max_trajectories:
        # Unit-aligned rendering is quadratic in Units per trajectory, so a
        # corpus of thousands of trajectories must be subsampled before the
        # cache build rather than after.
        chosen = random.Random(
            stable_sample_seed(resolved_cache_seed(args), "trajectories", str(max_trajectories))
        ).sample(files, max_trajectories)
        files = sorted(chosen)
    return files


def _split_group_map(args: Any, files_by_id: Mapping[str, str]) -> dict[str, str]:
    """Map every trajectory ID to the key that must not cross split boundaries.

    ``agent_history_v2`` contains the same benchmark task solved by several
    checkpoints, so grouping by ``query_id`` is required to keep near-duplicate
    trajectories out of both train and held-out splits.
    """

    split_group = str(_get_arg(args, "split_group", "file") or "file")
    if split_group == "file":
        return {instance_id: instance_id for instance_id in files_by_id}
    groups: dict[str, str] = {}
    for instance_id, path in files_by_id.items():
        header = _scan_trajectory_header(path)
        query_id = str(header.get("query_id") or "")
        groups[instance_id] = query_id or instance_id
    return groups


def _source_fingerprint(files_by_id: Mapping[str, str]) -> str:
    """Hash source identity so changed trajectories invalidate the cache.

    Uses path/size/mtime rather than full file bytes so long Unit cache builds
    remain practical on 8K/16K windows while still detecting typical edits.
    """

    digest = hashlib.sha256()
    for instance_id in sorted(files_by_id):
        path = Path(files_by_id[instance_id])
        stat = path.stat()
        digest.update(instance_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(int(stat.st_mtime_ns)).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def cache_fingerprint(
    args: Any,
    tokenizer: Any,
    *,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Return every input that can alter schema-v4 sample identity or tokens."""

    budgets = _budget_config(args)
    fingerprint: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "format": "causal_text_unit",
        "model_path": str(_get_arg(args, "model_path", "")),
        "trajectory_glob": str(_get_arg(args, "trajectory_glob", "")),
        "resolved_manifest": str(_get_arg(args, "resolved_manifest", "") or ""),
        "resolved_key": str(_get_arg(args, "resolved_key", "B_noplan")),
        **budgets,
        "train_ratio": float(_get_arg(args, "train_ratio", 0.8)),
        "val_ratio": float(_get_arg(args, "val_ratio", 0.1)),
        "test_ratio": float(_get_arg(args, "test_ratio", 0.1)),
        "cache_seed": resolved_cache_seed(args),
        "seed_algorithm": "sha256-first-64-bits",
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "window_policy": "contiguous-complete-units-pending-in-recent",
        **_data_source_config(args),
    }
    if source_fingerprint is not None:
        fingerprint["source_fingerprint"] = source_fingerprint
    return fingerprint


def _load_trajectory(
    path: str,
    instance_id: str,
    *,
    reasoning_mode: str = "drop",
) -> UnitizedTrajectory:
    """Load one supported linear trajectory and create its causal Units.

    ``swe_history_v1`` stores ``instance_id`` and must agree with its filename.
    ``agent_history_v2`` identifies a task by ``query_id`` while the filename
    additionally encodes the producing run, so the filename stays authoritative
    for trajectory identity.
    """

    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    messages = payload.get("messages")
    if messages is None:
        messages = payload.get("history")
    if not isinstance(messages, list):
        raise ValueError("trajectory must contain a linear messages or history list")
    payload_instance_id = str(payload.get("instance_id") or instance_id)
    if payload_instance_id != instance_id:
        raise ValueError(
            f"trajectory instance_id {payload_instance_id!r} does not match filename {instance_id!r}"
        )
    return unitize_messages(messages, instance_id, reasoning_mode=reasoning_mode)


def _tool_metadata(unit: TextUnit) -> dict[str, Any]:
    """Collect target actions and causal input tool-result metadata."""

    actions = [
        {
            "name": event.tool_name,
            "arguments": dict(event.tool_arguments or {}),
            "tool_call_id": event.tool_call_id,
        }
        for event in unit.tool_actions
    ]
    input_results = [
        {
            "name": event.tool_name,
            "tool_call_id": event.tool_call_id,
            "message_index": event.message_index,
        }
        for event in unit.input_events
        if event.type == "environment_observation"
        and (event.tool_name or event.tool_call_id or event.role == "tool")
    ]
    return {
        "actions": actions,
        "input_results": input_results,
        "has_tool_action": bool(actions),
    }


def _make_cache_sample(
    rendered: Mapping[str, Any],
    unit: TextUnit,
    *,
    instance_id: str,
    split: str,
    trajectory_path: str,
) -> dict[str, Any]:
    """Create one compact serialized sample with auditable metadata."""

    sample_id = f"{unit.unit_id}:target"
    tools = _tool_metadata(unit)
    first_action = tools["actions"][0] if tools["actions"] else {}
    return {
        "old_ids": torch.tensor(rendered["old_ids"], dtype=torch.int32),
        "recent_ids": torch.tensor(rendered["recent_ids"], dtype=torch.int32),
        "target_ids": torch.tensor(rendered["target_ids"], dtype=torch.int32),
        "full_raw_ids": torch.tensor(rendered["full_raw_ids"], dtype=torch.int32),
        "budget_token_recent_ids": torch.tensor(
            rendered["budget_token_recent_ids"], dtype=torch.int32
        ),
        "budget_unit_recent_ids": torch.tensor(
            rendered["budget_unit_recent_ids"], dtype=torch.int32
        ),
        "old_unit_token_ids": [
            torch.tensor(token_ids, dtype=torch.int32)
            for token_ids in rendered["old_unit_token_ids"]
        ],
        "actual_tokens": dict(rendered["actual_tokens"]),
        "old_token_count": int(rendered["actual_tokens"]["old"]),
        "recent_token_count": int(rendered["actual_tokens"]["recent"]),
        "target_token_count": int(rendered["actual_tokens"]["target"]),
        "sample_id": sample_id,
        "instance_id": instance_id,
        "split": split,
        "trajectory": trajectory_path,
        "unit_id": unit.unit_id,
        "unit_ordinal": unit.ordinal,
        "assistant_message_index": unit.assistant_message_index,
        "unit_ids": dict(rendered["unit_ids"]),
        "old_unit_ids": list(rendered["old_unit_ids"]),
        "recent_unit_ids": list(rendered["recent_unit_ids"]),
        "budget_unit_ids": list(rendered["budget_unit_ids"]),
        "target_unit_id": rendered["target_unit_id"],
        "pending_input": dict(rendered["pending_input"]),
        "dropped_prefix": dict(rendered["dropped_prefix"]),
        "tool_metadata": tools,
        "tool_name": str(first_action.get("name") or ""),
        "tool_arguments": dict(first_action.get("arguments") or {}),
    }


def _collect_split(
    *,
    files_by_id: Mapping[str, str],
    instance_ids: Sequence[str],
    split: str,
    args: Any,
    tokenizer: Any,
    max_samples: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build capped per-trajectory buckets and fill the split round-robin."""

    budgets = _budget_config(args)
    stats = {
        "files_seen": 0,
        "units_seen": 0,
        "usable": 0,
        "over_budget": 0,
        "errors": 0,
        "capped": 0,
        "trailing_input_messages": 0,
    }
    reasoning_mode = str(_get_arg(args, "reasoning_mode", "drop") or "drop")
    buckets: dict[str, list[dict[str, Any]]] = {}
    for instance_id in instance_ids:
        try:
            trajectory = _load_trajectory(
                files_by_id[instance_id],
                instance_id,
                reasoning_mode=reasoning_mode,
            )
        except Exception:
            stats["errors"] += 1
            continue
        stats["files_seen"] += 1
        stats["units_seen"] += len(trajectory.units)
        stats["trailing_input_messages"] += len(trajectory.trailing_input_messages)
        indices = list(range(len(trajectory.units)))
        random.Random(
            stable_sample_seed(resolved_cache_seed(args), split, instance_id)
        ).shuffle(indices)
        candidates: list[dict[str, Any]] = []
        for target_index in indices:
            if len(candidates) >= budgets["per_trajectory_cap"]:
                stats["capped"] += 1
                break
            try:
                rendered = render_unit_windows(
                    tokenizer,
                    trajectory.units,
                    target_index,
                    budgets["old_tokens"],
                    budgets["recent_tokens"],
                    budgets["target_tokens"],
                    budgets["memory_tokens"],
                )
            except Exception:
                stats["errors"] += 1
                continue
            if rendered is None:
                stats["over_budget"] += 1
                continue
            candidates.append(
                _make_cache_sample(
                    rendered,
                    trajectory.units[target_index],
                    instance_id=instance_id,
                    split=split,
                    trajectory_path=files_by_id[instance_id],
                )
            )
            stats["usable"] += 1
        if candidates:
            buckets[instance_id] = candidates

    samples: list[dict[str, Any]] = []
    active_ids = sorted(buckets)
    pointers = {instance_id: 0 for instance_id in active_ids}
    while len(samples) < max_samples and active_ids:
        next_ids: list[str] = []
        for instance_id in active_ids:
            pointer = pointers[instance_id]
            bucket = buckets[instance_id]
            if pointer >= len(bucket):
                continue
            samples.append(bucket[pointer])
            pointers[instance_id] += 1
            if pointers[instance_id] < len(bucket):
                next_ids.append(instance_id)
            if len(samples) >= max_samples:
                break
        active_ids = next_ids
    return samples, stats


def build_cache(
    args: Any,
    tokenizer: Any,
    cache_path: str | Path,
    rank: int = 0,
) -> dict[str, Any] | None:
    """Build and atomically write a deterministic schema-v4 Unit cache.

    Splits are assigned at trajectory level.  Candidate target order within
    each trajectory uses a stable SHA-256-derived seed, each trajectory is
    capped, and global split limits are filled round-robin across trajectory
    buckets.  Rank zero performs the write; nonzero ranks return ``None`` so a
    distributed caller can place its own barriers around cache construction.
    """

    if rank != 0:
        return None
    files = _trajectory_files(args)
    files_by_id: dict[str, str] = {}
    for path in files:
        instance_id = Path(path).stem
        if instance_id in files_by_id:
            raise ValueError(f"duplicate trajectory instance_id: {instance_id}")
        files_by_id[instance_id] = path
    if not files_by_id:
        raise RuntimeError("no trajectory files matched")

    group_by_id = _split_group_map(args, files_by_id)
    group_splits = split_instance_ids(
        sorted(set(group_by_id.values())),
        seed=resolved_cache_seed(args),
        train_ratio=float(_get_arg(args, "train_ratio", 0.8)),
        val_ratio=float(_get_arg(args, "val_ratio", 0.1)),
        test_ratio=float(_get_arg(args, "test_ratio", 0.1)),
    )
    splits = {
        split: sorted(
            instance_id
            for instance_id, group in group_by_id.items()
            if group in set(group_splits[split])
        )
        for split in SPLIT_NAMES
    }
    budgets = _budget_config(args)
    limits = {
        "train": budgets["max_samples"],
        "val": budgets["max_val_samples"],
        "test": budgets["max_test_samples"],
    }
    samples: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, dict[str, int]] = {}
    for split in SPLIT_NAMES:
        samples[split], stats[split] = _collect_split(
            files_by_id=files_by_id,
            instance_ids=splits[split],
            split=split,
            args=args,
            tokenizer=tokenizer,
            max_samples=limits[split],
        )
    if limits["train"] > 0 and not samples["train"]:
        raise RuntimeError(f"no usable train samples found: {stats}")

    sample_ids = {
        split: [sample["sample_id"] for sample in samples[split]]
        for split in SPLIT_NAMES
    }
    source_digest = _source_fingerprint(files_by_id)
    fingerprint = cache_fingerprint(
        args,
        tokenizer,
        source_fingerprint=source_digest,
    )
    payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "samples": samples,
        "stats": stats,
        "split_ids": {split: list(splits[split]) for split in SPLIT_NAMES},
        "sample_ids": sample_ids,
        "sample_ids_fingerprint": sample_ids_fingerprint(sample_ids),
        "fingerprint": fingerprint,
        "fingerprint_digest": _sha256_json(fingerprint),
        "seed": resolved_cache_seed(args),
        "seed_algorithm": "sha256-first-64-bits",
    }
    validate_cache_payload(payload, args, tokenizer)

    destination = Path(cache_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return payload


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping or raise a precise cache error."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _validate_tensor(value: Any, label: str) -> torch.Tensor:
    """Validate one serialized, one-dimensional integral token tensor."""

    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{label} must be a tensor")
    if value.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if value.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise ValueError(f"{label} must have an integer dtype")
    if value.numel() and bool(torch.any(value < 0)):
        raise ValueError(f"{label} contains a negative token ID")
    return value


def validate_cache_payload(
    payload: Mapping[str, Any],
    args: Any | None = None,
    tokenizer: Any | None = None,
) -> None:
    """Strictly validate schema identity, split isolation, and every sample.

    When ``args`` and ``tokenizer`` are supplied, source bytes and all
    tokenization-affecting configuration are recomputed and must exactly match
    the stored fingerprint.  Structural validation is always performed,
    including ID digests, token counts and maxima, per-trajectory caps,
    dropped-prefix metadata, Unit identities, and tool metadata.
    """

    root = _require_mapping(payload, "cache payload")
    if root.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"cache schema mismatch: expected {CACHE_SCHEMA_VERSION}, "
            f"got {root.get('schema_version')!r}"
        )
    if root.get("seed_algorithm") != "sha256-first-64-bits":
        raise ValueError("cache seed algorithm mismatch")

    fingerprint = _require_mapping(root.get("fingerprint"), "fingerprint")
    if fingerprint.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("fingerprint schema mismatch")
    if root.get("fingerprint_digest") != _sha256_json(fingerprint):
        raise ValueError("cache fingerprint digest mismatch")
    if args is not None or tokenizer is not None:
        if args is None or tokenizer is None:
            raise ValueError("args and tokenizer must be supplied together")
        current_files = _trajectory_files(args)
        files_by_id = {Path(path).stem: path for path in current_files}
        if len(files_by_id) != len(current_files):
            raise ValueError("duplicate trajectory IDs while validating cache")
        expected = cache_fingerprint(
            args,
            tokenizer,
            source_fingerprint=_source_fingerprint(files_by_id),
        )
        if dict(fingerprint) != expected:
            differing = sorted(
                key
                for key in set(fingerprint) | set(expected)
                if fingerprint.get(key) != expected.get(key)
            )
            raise ValueError(f"cache fingerprint mismatch for: {', '.join(differing)}")
        if root.get("seed") != resolved_cache_seed(args):
            raise ValueError("cache seed metadata mismatch")

    samples = _require_mapping(root.get("samples"), "samples")
    split_ids = _require_mapping(root.get("split_ids"), "split_ids")
    sample_ids = _require_mapping(root.get("sample_ids"), "sample_ids")
    if set(samples) != set(SPLIT_NAMES):
        raise ValueError("samples must contain exactly train/val/test")
    if set(split_ids) != set(SPLIT_NAMES):
        raise ValueError("split_ids must contain exactly train/val/test")
    if set(sample_ids) != set(SPLIT_NAMES):
        raise ValueError("sample_ids must contain exactly train/val/test")
    if root.get("sample_ids_fingerprint") != sample_ids_fingerprint(sample_ids):
        raise ValueError("sample_ids fingerprint mismatch")

    split_sets: dict[str, set[str]] = {}
    for split in SPLIT_NAMES:
        ids = split_ids[split]
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ValueError(f"split_ids[{split}] must be a list of strings")
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate trajectory ID in {split}")
        split_sets[split] = set(ids)
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1 :]:
            if split_sets[left] & split_sets[right]:
                raise ValueError(f"trajectory leakage between {left} and {right}")

    budgets = {
        "old": int(fingerprint.get("old_tokens", -1)),
        "recent": int(fingerprint.get("recent_tokens", -1)),
        "target": int(fingerprint.get("target_tokens", -1)),
    }
    if any(value < 0 for value in budgets.values()):
        raise ValueError("fingerprint contains invalid token budgets")
    limits = {
        "train": int(fingerprint.get("max_samples", -1)),
        "val": int(fingerprint.get("max_val_samples", -1)),
        "test": int(fingerprint.get("max_test_samples", -1)),
    }
    cap = int(fingerprint.get("per_trajectory_cap", -1))
    if any(value < 0 for value in limits.values()) or cap <= 0:
        raise ValueError("fingerprint contains invalid sample limits")

    globally_seen_samples: set[str] = set()
    globally_seen_units: set[str] = set()
    for split in SPLIT_NAMES:
        split_samples = samples[split]
        ids = sample_ids[split]
        if not isinstance(split_samples, list) or not isinstance(ids, list):
            raise ValueError(f"{split} samples and sample_ids must be lists")
        if len(split_samples) > limits[split]:
            raise ValueError(f"{split} exceeds its sample limit")
        actual_ids = [sample.get("sample_id") for sample in split_samples]
        if ids != actual_ids:
            raise ValueError(f"{split} sample IDs do not match sample order")
        counts: Counter[str] = Counter()
        for sample_index, sample_value in enumerate(split_samples):
            sample = _require_mapping(
                sample_value,
                f"{split} sample {sample_index}",
            )
            required = {
                "old_ids",
                "recent_ids",
                "target_ids",
                "full_raw_ids",
                "budget_token_recent_ids",
                "budget_unit_recent_ids",
                "old_unit_token_ids",
                "actual_tokens",
                "old_token_count",
                "recent_token_count",
                "target_token_count",
                "sample_id",
                "instance_id",
                "split",
                "unit_id",
                "unit_ordinal",
                "assistant_message_index",
                "unit_ids",
                "old_unit_ids",
                "recent_unit_ids",
                "budget_unit_ids",
                "target_unit_id",
                "pending_input",
                "dropped_prefix",
                "tool_metadata",
                "tool_name",
                "tool_arguments",
            }
            missing = sorted(required - set(sample))
            if missing:
                raise ValueError(f"sample missing fields: {', '.join(missing)}")
            sample_id = sample["sample_id"]
            instance_id = sample["instance_id"]
            unit_id = sample["unit_id"]
            if not all(isinstance(value, str) and value for value in (sample_id, instance_id, unit_id)):
                raise ValueError("sample, instance, and Unit IDs must be non-empty strings")
            if sample_id in globally_seen_samples:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            if unit_id in globally_seen_units:
                raise ValueError(f"duplicate target unit_id: {unit_id}")
            globally_seen_samples.add(sample_id)
            globally_seen_units.add(unit_id)
            if sample["split"] != split:
                raise ValueError("sample split metadata mismatch")
            if instance_id not in split_sets[split]:
                raise ValueError("sample trajectory is not assigned to its split")
            if sample["target_unit_id"] != unit_id:
                raise ValueError("target Unit ID mismatch")
            if not sample_id.startswith(unit_id + ":"):
                raise ValueError("sample_id is not derived from target unit_id")
            if int(sample["unit_ordinal"]) < 0 or int(sample["assistant_message_index"]) < 0:
                raise ValueError("negative Unit metadata index")
            counts[instance_id] += 1

            actual = _require_mapping(sample["actual_tokens"], "actual_tokens")
            for window in ("old", "recent", "target"):
                tensor = _validate_tensor(sample[f"{window}_ids"], f"{window}_ids")
                if int(actual.get(window, -1)) != tensor.numel():
                    raise ValueError(f"{window} actual token count mismatch")
                if int(sample[f"{window}_token_count"]) != tensor.numel():
                    raise ValueError(f"{window} flat token count mismatch")
                if tensor.numel() > budgets[window]:
                    raise ValueError(f"{window} token budget exceeded")
            if sample["target_ids"].numel() == 0:
                raise ValueError("target_ids must not be empty")
            full_raw = _validate_tensor(sample["full_raw_ids"], "full_raw_ids")
            budget_token = _validate_tensor(
                sample["budget_token_recent_ids"], "budget_token_recent_ids"
            )
            budget_unit = _validate_tensor(
                sample["budget_unit_recent_ids"], "budget_unit_recent_ids"
            )
            strict_budget = int(fingerprint.get("memory_tokens", -1)) + budgets["recent"]
            for name, tensor in (
                ("full_raw", full_raw),
                ("budget_token_recent", budget_token),
                ("budget_unit_recent", budget_unit),
            ):
                if int(actual.get(name, -1)) != tensor.numel():
                    raise ValueError(f"{name} actual token count mismatch")
            if budget_token.numel() > strict_budget or budget_unit.numel() > strict_budget:
                raise ValueError("budget-matched recent baseline exceeds token budget")
            if budget_token.numel() != min(full_raw.numel(), strict_budget):
                raise ValueError("strict token baseline does not use the available budget")

            old_unit_ids = sample["old_unit_ids"]
            recent_unit_ids = sample["recent_unit_ids"]
            if not isinstance(old_unit_ids, list) or not isinstance(recent_unit_ids, list):
                raise ValueError("window Unit IDs must be lists")
            budget_unit_ids = sample["budget_unit_ids"]
            if not isinstance(budget_unit_ids, list):
                raise ValueError("budget Unit IDs must be a list")
            old_unit_token_ids = sample["old_unit_token_ids"]
            if not isinstance(old_unit_token_ids, list) or len(old_unit_token_ids) != len(old_unit_ids):
                raise ValueError("old Unit token chunks must align with old Unit IDs")
            for chunk in old_unit_token_ids:
                _validate_tensor(chunk, "old_unit_token_ids item")
            if len(set(old_unit_ids + recent_unit_ids + [unit_id])) != (
                len(old_unit_ids) + len(recent_unit_ids) + 1
            ):
                raise ValueError("a Unit appears in more than one window")
            unit_ids = _require_mapping(sample["unit_ids"], "unit_ids")
            if (
                unit_ids.get("old") != old_unit_ids
                or unit_ids.get("recent_completed") != recent_unit_ids
                or unit_ids.get("pending") != unit_id
                or unit_ids.get("target") != unit_id
            ):
                raise ValueError("unit_ids summary mismatch")

            pending = _require_mapping(sample["pending_input"], "pending_input")
            if pending.get("unit_id") != unit_id:
                raise ValueError("pending input is not attached to target Unit")
            message_indices = pending.get("message_indices")
            event_types = pending.get("event_types")
            if not isinstance(message_indices, list) or not isinstance(event_types, list):
                raise ValueError("pending input metadata must contain lists")
            if int(pending.get("message_count", -1)) < 0:
                raise ValueError("invalid pending input message count")
            if any(
                event_type not in {"human_input", "environment_observation"}
                for event_type in event_types
            ):
                raise ValueError("pending input contains an output event")
            if any(
                int(message_index) >= int(sample["assistant_message_index"])
                for message_index in message_indices
            ):
                raise ValueError("pending input does not precede target assistant")

            dropped = _require_mapping(sample["dropped_prefix"], "dropped_prefix")
            dropped_ids = dropped.get("unit_ids")
            if not isinstance(dropped_ids, list):
                raise ValueError("dropped_prefix unit_ids must be a list")
            if int(dropped.get("unit_count", -1)) != len(dropped_ids):
                raise ValueError("dropped_prefix Unit count mismatch")
            if int(dropped.get("message_count", -1)) < 0 or int(dropped.get("token_count", -1)) < 0:
                raise ValueError("invalid dropped_prefix counts")
            if set(dropped_ids) & set(old_unit_ids + recent_unit_ids + [unit_id]):
                raise ValueError("dropped prefix overlaps a retained Unit")

            tools = _require_mapping(sample["tool_metadata"], "tool_metadata")
            actions = tools.get("actions")
            input_results = tools.get("input_results")
            if not isinstance(actions, list) or not isinstance(input_results, list):
                raise ValueError("tool metadata actions/results must be lists")
            if bool(tools.get("has_tool_action")) != bool(actions):
                raise ValueError("tool action flag mismatch")
            for action in actions:
                action_map = _require_mapping(action, "tool action")
                if not isinstance(action_map.get("name", ""), str):
                    raise ValueError("tool action name must be a string")
                if not isinstance(action_map.get("arguments", {}), Mapping):
                    raise ValueError("tool arguments must be a mapping")
            first_action = actions[0] if actions else {}
            if sample["tool_name"] != first_action.get("name", ""):
                raise ValueError("first tool name metadata mismatch")
            if dict(sample["tool_arguments"]) != dict(first_action.get("arguments", {})):
                raise ValueError("first tool arguments metadata mismatch")
        if any(count > cap for count in counts.values()):
            raise ValueError(f"{split} exceeds per-trajectory cap")


class TextUnitDataset(Dataset):
    """Validated random-access Dataset over one schema-v4 cache split.

    Token tensors are exposed as ``torch.long`` for embedding lookup while all
    provenance metadata remains available to evaluation and paired-cache
    checks.  Validation occurs once during construction, never lazily after
    training has started.
    """

    def __init__(
        self,
        cache: str | Path | Mapping[str, Any],
        split: str,
        args: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split: {split!r}")
        if isinstance(cache, Mapping):
            payload = cache
        else:
            payload = torch.load(Path(cache), map_location="cpu", weights_only=False)
        validate_cache_payload(payload, args, tokenizer)
        self.samples = list(payload["samples"][split])
        self.split = split
        self.split_ids = list(payload["split_ids"][split])
        self.sample_ids = list(payload["sample_ids"][split])
        self.fingerprint = dict(payload["fingerprint"])
        self.sample_ids_fingerprint = str(payload["sample_ids_fingerprint"])

    def __len__(self) -> int:
        """Return the number of samples in this split."""

        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one variable-length sample and all provenance metadata."""

        item = self.samples[index]
        result = dict(item)
        result["old_ids"] = item["old_ids"].long()
        result["recent_ids"] = item["recent_ids"].long()
        result["target_ids"] = item["target_ids"].long()
        result["full_raw_ids"] = item["full_raw_ids"].long()
        result["budget_token_recent_ids"] = item["budget_token_recent_ids"].long()
        result["budget_unit_recent_ids"] = item["budget_unit_recent_ids"].long()
        result["old_unit_token_ids"] = [
            chunk.long() for chunk in item["old_unit_token_ids"]
        ]
        return result


CachedTextUnitDataset = TextUnitDataset
"""Compatibility name emphasizing that :class:`TextUnitDataset` is cached."""

CachedSamples = TextUnitDataset
"""Compatibility alias using the base trainer's name."""


def _pad_sequences(
    sequences: Sequence[torch.Tensor],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad variable token sequences and return IDs, mask, and lengths."""

    lengths = torch.tensor([sequence.numel() for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max().item()) if len(lengths) else 0
    ids = torch.full((len(sequences), max_length), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(sequences), max_length), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        length = sequence.numel()
        if length:
            ids[row, :length] = sequence.long()
            mask[row, :length] = True
    return ids, mask, lengths


def collate_text_units(
    batch: Sequence[Mapping[str, Any]],
    pad_id: int,
) -> dict[str, Any]:
    """Collate variable old/recent/target lengths with explicit masks.

    All three token windows are independently right-padded.  Boolean masks and
    integer lengths make padding unambiguous, including a legitimate empty old
    window.  Non-token fields are retained as aligned Python lists.
    """

    if not batch:
        raise ValueError("cannot collate an empty batch")
    old_ids, old_mask, old_lengths = _pad_sequences(
        [item["old_ids"] for item in batch],
        pad_id,
    )
    recent_ids, recent_mask, recent_lengths = _pad_sequences(
        [item["recent_ids"] for item in batch],
        pad_id,
    )
    target_ids, target_mask, target_lengths = _pad_sequences(
        [item["target_ids"] for item in batch],
        pad_id,
    )
    full_raw_ids, full_raw_mask, full_raw_lengths = _pad_sequences(
        [item["full_raw_ids"] for item in batch],
        pad_id,
    )
    budget_token_recent_ids, budget_token_recent_mask, budget_token_recent_lengths = (
        _pad_sequences(
            [item["budget_token_recent_ids"] for item in batch],
            pad_id,
        )
    )
    budget_unit_recent_ids, budget_unit_recent_mask, budget_unit_recent_lengths = (
        _pad_sequences(
            [item["budget_unit_recent_ids"] for item in batch],
            pad_id,
        )
    )
    token_fields = {
        "old_ids",
        "recent_ids",
        "target_ids",
        "full_raw_ids",
        "budget_token_recent_ids",
        "budget_unit_recent_ids",
    }
    metadata_keys = sorted(set().union(*(set(item) for item in batch)) - token_fields)
    result: dict[str, Any] = {
        "old_ids": old_ids,
        "old_mask": old_mask,
        "old_lengths": old_lengths,
        "recent_ids": recent_ids,
        "recent_mask": recent_mask,
        "recent_lengths": recent_lengths,
        "target_ids": target_ids,
        "target_mask": target_mask,
        "target_lengths": target_lengths,
        "full_raw_ids": full_raw_ids,
        "full_raw_mask": full_raw_mask,
        "full_raw_lengths": full_raw_lengths,
        "budget_token_recent_ids": budget_token_recent_ids,
        "budget_token_recent_mask": budget_token_recent_mask,
        "budget_token_recent_lengths": budget_token_recent_lengths,
        "budget_unit_recent_ids": budget_unit_recent_ids,
        "budget_unit_recent_mask": budget_unit_recent_mask,
        "budget_unit_recent_lengths": budget_unit_recent_lengths,
    }
    for key in metadata_keys:
        result[key] = [item.get(key) for item in batch]
    return result


collate_samples = collate_text_units
"""Compatibility alias for :func:`collate_text_units` (base trainer name)."""
