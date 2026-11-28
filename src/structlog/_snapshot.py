# SPDX-License-Identifier: MIT OR Apache-2.0
# This file is dual licensed under the terms of the Apache License, Version
# 2.0, and the MIT License.  See the LICENSE file in the root of this
# repository for complete details.

"""
Freezing of event dictionaries and per-output redaction of structured fields.

This is the implementation of *structlog*'s optional output redaction mode.
The public entry points live in :mod:`structlog` (``configure(snapshot=...)``)
and :mod:`structlog.stdlib` (`ProcessorFormatter`, queue adapters).
"""

from __future__ import annotations

import contextvars
import threading

from typing import (
    Any,
    Collection,
    Mapping,
    MutableMapping,
    NamedTuple,
)


REDACTED = "[REDACTED]"
"""
The string that replaces values of forbidden fields.

.. versionadded:: 25.4.0
"""


# A private field that ships a pre-built snapshot to the worker thread of
# asynchronous log methods.  It never reaches processors or the wrapped logger
# because `_process_event` removes it first.
_SNAPSHOT_KW = "_structlog_event_snapshot"

# Logging machinery may attach arbitrary, non-JSON objects (exception tuples,
# `LogRecord`s, ...) to those keys.  They're structural logging metadata, not
# user data, and are passed through unchanged.
_OPAQUE_KEYS = frozenset(
    {
        "_from_structlog",
        "_logger",
        "_name",
        "_record",
        "exc_info",
        "stack_info",
    }
)

_ALLOWED_SCALARS = (str, int, float, bool, type(None))

# Mutable container to avoid a module-level ``global`` statement.
_ENABLED = [False]

# Thread-local stack of the frozen context variables that belong to the event
# that's currently being processed.  `merge_contextvars` consults it so that
# context variables are merged with their snapshot-time values instead of their
# current ones.
_local = threading.local()


class Snapshot(NamedTuple):
    """
    A frozen view of an event and of the context variables at emission time.
    """

    event_dict: MutableMapping[str, Any]
    contextvars: Mapping[str, Any]


def enable(enabled: bool) -> None:
    """
    Turn the freezing mode on or off.

    Called by `structlog.configure` and `structlog.reset_defaults`.
    """
    _ENABLED[0] = bool(enabled)


def is_enabled() -> bool:
    """
    Return whether event dictionaries are frozen on emission.
    """
    return _ENABLED[0]


def snapshot_event_dict(
    context: Mapping[str, Any],
    event: Any,
    event_kw: Mapping[str, Any],
) -> Snapshot:
    """
    Merge *context*, *event_kw*, and *event* into a frozen snapshot.

    The merge order mirrors the one used by the un-frozen path: the bound
    context is the base, fields passed to the log method override it, and
    ``event`` is added last.

    Context variables are frozen too, but not merged yet: they keep their
    usual place in the merge order and are only added if
    `structlog.contextvars.merge_contextvars` is part of the processor chain.

    The result is a deep copy, so later mutation of the originals cannot
    change the log entry.

    Raises:
        ValueError: If the data contains a cycle, a non-string dictionary
            key, or a value that isn't a dict, list, tuple, or JSON scalar.
    """
    ed: dict[str, Any] = dict(context)
    ed.update(event_kw)
    if event is not None:
        ed["event"] = event

    return Snapshot(
        event_dict=_freeze_dict(ed, set(), opaque_top=True),
        contextvars=_freeze_dict(_contextvars_items(), set()),
    )


def snapshot_event_dict_for_async(
    context: Mapping[str, Any],
    event: Any,
    event_kw: Mapping[str, Any],
) -> Mapping[str, Any]:
    """
    Return a copy of *event_kw* that carries a frozen snapshot.

    Must be called inside the coroutine **before** its first ``await`` so that
    the context variables of the running task are included.  If the freezing
    mode is disabled, *event_kw* is returned unchanged.

    Raises:
        ValueError: If the event data can't be frozen.
    """
    if not is_enabled():
        return event_kw

    kw = dict(event_kw)
    kw[_SNAPSHOT_KW] = snapshot_event_dict(context, event, kw)

    return kw


def pop_snapshot_marker(
    event_kw: MutableMapping[str, Any],
) -> Snapshot | None:
    """
    Remove and return a snapshot that was attached by asynchronous methods.
    """
    return event_kw.pop(_SNAPSHOT_KW, None)


def push_frozen_contextvars(contextvars: Mapping[str, Any]) -> None:
    """
    Make *contextvars* the frozen context variables for the current thread.
    """
    stack: list[Mapping[str, Any]] | None = getattr(_local, "stack", None)
    if stack is None:
        stack = []
        _local.stack = stack
    stack.append(contextvars)


def pop_frozen_contextvars() -> None:
    """
    Undo the last `push_frozen_contextvars`.
    """
    stack = getattr(_local, "stack", None)
    if stack:
        stack.pop()
        if not stack:
            del _local.stack


def get_frozen_contextvars() -> Mapping[str, Any] | None:
    """
    Return the frozen context variables for the current thread, if any.
    """
    stack = getattr(_local, "stack", None)
    if stack:
        return stack[-1]

    return None


def freeze_event_dict(
    event_dict: Mapping[str, Any],
) -> MutableMapping[str, Any]:
    """
    Deep-copy *event_dict* and validate that it only contains supported data.

    Raises:
        ValueError: On cycles or unsupported values.
    """
    return _freeze_dict(event_dict, set(), opaque_top=True)


def redact_event_dict(
    event_dict: Mapping[str, Any],
    forbidden: Collection[str],
    *,
    strict: bool = False,
) -> MutableMapping[str, Any]:
    """
    Return an independent deep copy of *event_dict* with *forbidden* keys
    replaced by `REDACTED`.

    String keys are matched exactly at every nesting level.  Values of
    matching keys are replaced as a whole and are not traversed.

    If *strict* is `False` (the default), values outside the supported data
    model are kept by reference instead of raising.  This is useful for
    output-side processing, where processors may have added opaque objects
    after the event was frozen.

    Raises:
        ValueError: On cycles or, if *strict*, unsupported values outside of
            redacted branches.
    """
    return _redact_dict(event_dict, frozenset(forbidden), set(), strict=strict)


def copy_event_dict(event_dict: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """
    Return an independent deep copy of *event_dict*.

    Values outside the supported data model are kept by reference.  This is
    used on the output side to isolate formatters without re-validating data
    that processors may have added after freezing.
    """
    return _copy_dict(event_dict, set())


def _contextvars_items() -> Mapping[str, Any]:
    """
    Return the current *structlog* contextvars without the key prefix.

    Imported lazily to avoid a circular import at package initialization.
    """
    from .contextvars import STRUCTLOG_KEY_PREFIX, STRUCTLOG_KEY_PREFIX_LEN

    rv = {}
    ctx = contextvars.copy_context()
    for var in ctx:
        name = getattr(var, "name", "")
        if name.startswith(STRUCTLOG_KEY_PREFIX):
            value = ctx[var]
            if value is not Ellipsis:
                rv[name[STRUCTLOG_KEY_PREFIX_LEN:]] = value

    return rv


def _copy_value(value: Any, stack: set[int]) -> Any:
    if isinstance(value, _ALLOWED_SCALARS):
        return value

    if isinstance(value, dict):
        return _copy_dict(value, stack)

    if isinstance(value, list):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return [_copy_value(v, stack) for v in value]
        finally:
            stack.discard(id(value))

    if isinstance(value, tuple):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return tuple(_copy_value(v, stack) for v in value)
        finally:
            stack.discard(id(value))

    return value


def _copy_dict(
    value: Mapping[Any, Any], stack: set[int]
) -> MutableMapping[Any, Any]:
    _check_cycle(value, stack)
    stack.add(id(value))
    try:
        return {key: _copy_value(val, stack) for key, val in value.items()}
    finally:
        stack.discard(id(value))


def _freeze_value(value: Any, stack: set[int]) -> Any:
    if isinstance(value, _ALLOWED_SCALARS):
        return value

    if isinstance(value, dict):
        return _freeze_dict(value, stack)

    if isinstance(value, list):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return [_freeze_value(v, stack) for v in value]
        finally:
            stack.discard(id(value))

    if isinstance(value, tuple):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return tuple(_freeze_value(v, stack) for v in value)
        finally:
            stack.discard(id(value))

    return _raise_unsupported(value)


def _freeze_dict(
    value: Mapping[Any, Any],
    stack: set[int],
    *,
    opaque_top: bool = False,
) -> MutableMapping[str, Any]:
    _check_cycle(value, stack)
    _check_string_keys(value)
    stack.add(id(value))
    try:
        rv: dict[str, Any] = {}
        for key, val in value.items():
            if opaque_top and key in _OPAQUE_KEYS:
                # Logging metadata (exception tuples etc.) isn't part of the
                # user-controlled structured data and may contain objects
                # that aren't JSON scalars.
                rv[key] = val
            else:
                rv[key] = _freeze_value(val, stack)

        return rv
    finally:
        stack.discard(id(value))


def _redact_value(
    value: Any,
    forbidden: frozenset[str],
    stack: set[int],
    strict: bool,
) -> Any:
    if isinstance(value, _ALLOWED_SCALARS):
        return value

    if isinstance(value, dict):
        return _redact_dict(value, forbidden, stack, strict=strict)

    if isinstance(value, list):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return [_redact_value(v, forbidden, stack, strict) for v in value]
        finally:
            stack.discard(id(value))

    if isinstance(value, tuple):
        _check_cycle(value, stack)
        stack.add(id(value))
        try:
            return tuple(
                _redact_value(v, forbidden, stack, strict) for v in value
            )
        finally:
            stack.discard(id(value))

    if strict:
        _raise_unsupported(value)

    return value


def _redact_dict(
    value: Mapping[Any, Any],
    forbidden: frozenset[str],
    stack: set[int],
    *,
    strict: bool = False,
) -> MutableMapping[str, Any]:
    _check_cycle(value, stack)
    stack.add(id(value))
    try:
        rv: dict[str, Any] = {}
        for key, val in value.items():
            if isinstance(key, str) and key in forbidden:
                rv[key] = REDACTED
            elif not isinstance(key, str):
                # Non-string keys can't be matched; pass them through
                # untouched instead of failing.  Strict mode (input side)
                # rejects them before we get here.
                rv[key] = val
            else:
                rv[key] = _redact_value(val, forbidden, stack, strict)

        return rv
    finally:
        stack.discard(id(value))


def _check_cycle(value: Any, stack: set[int]) -> None:
    if id(value) in stack:
        msg = "Cyclic event data is not supported in snapshot/redaction mode."
        raise ValueError(msg)


def _check_string_keys(value: Mapping[Any, Any]) -> None:
    for key in value:
        if not isinstance(key, str):
            msg = (
                "Only dictionaries with string keys are supported in "
                f"snapshot/redaction mode, got key {key!r}."
            )
            raise ValueError(msg)


def _raise_unsupported(value: Any) -> None:
    msg = (
        "Unsupported event data in snapshot/redaction mode: "
        f"{type(value).__name__!r}. Only dictionaries with string keys, "
        "lists, tuples, and JSON scalars (None, bool, int, float, str) are "
        "supported."
    )
    raise ValueError(msg)
