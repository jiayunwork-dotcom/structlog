"""
Demonstrate *structlog*'s snapshot mode and per-output redaction.

Run with ``python demo_snapshot_redaction.py``.

It shows:

1. When the event is frozen (sync and async) and that later mutation of the
   originals can't change an already-emitted entry.
2. That the same event can be redacted differently for different outputs.
3. That one output can't influence another (mutation, exceptions, ordering).
4. That structured snapshots survive a queue and a pickle round-trip.
"""

from __future__ import annotations

import asyncio
import logging
import pickle
import queue

from io import StringIO

import structlog


def section(title: str) -> None:
    print()
    print(f"=== {title} " + "=" * max(0, 70 - len(title)))


def json_formatter(forbidden_fields=None):
    from structlog.processors import JSONRenderer
    from structlog.stdlib import ProcessorFormatter

    return ProcessorFormatter(
        processors=[
            ProcessorFormatter.remove_processors_meta,
            JSONRenderer(),
        ],
        forbidden_fields=forbidden_fields,
    )


def handler(sio, forbidden_fields=None):
    from structlog.stdlib import ProcessorFormatter  # noqa: F401

    h = logging.StreamHandler(sio)
    h.setFormatter(json_formatter(forbidden_fields))

    return h


def sync_demo() -> None:
    section("1a. Snapshot point: sync")

    seen = []

    def capture(logger, name, event_dict):
        seen.append(event_dict)

        return event_dict

    structlog.configure(
        processors=[capture, structlog.processors.JSONRenderer()],
        snapshot=True,
    )

    payload = {"user": {"name": "alice", "password": "hunter2"}}
    log = structlog.get_logger().bind(payload=payload)
    log.info("login")

    payload["user"]["password"] = "CHANGED-LATER"

    print("logged:  ", seen[0])
    print("original:", payload)
    print("-> the emitted event still has 'hunter2'.")


async def async_demo() -> None:
    section("1b. Snapshot point: async (before the first await)")

    from structlog.contextvars import (
        bind_contextvars,
        clear_contextvars,
        merge_contextvars,
    )

    seen = []

    def capture(logger, name, event_dict):
        seen.append(event_dict)

        return event_dict

    structlog.configure(
        processors=[merge_contextvars, capture],
        snapshot=True,
    )
    bl = structlog.make_filtering_bound_logger(0)(
        structlog.ReturnLogger(), [merge_contextvars, capture], {}
    )

    bind_contextvars(req={"id": 1, "token": "s3cr3t"})
    task = asyncio.ensure_future(bl.ainfo("request"))
    await asyncio.sleep(0)
    # Re-bind and clear *after* the coroutine started but before it resumed.
    bind_contextvars(req={"id": 2, "token": "other"})
    clear_contextvars()
    await task

    print("logged:  ", seen[0])
    print("-> the event kept the contextvars from emission time.")


def multi_output_demo() -> None:
    section("2. Per-output redaction (one event, two policies)")

    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        snapshot=True,
    )

    internal_sio = StringIO()
    external_sio = StringIO()
    root = logging.getLogger()
    root.handlers = [
        handler(internal_sio),
        handler(external_sio, forbidden_fields={"password", "token"}),
    ]
    root.setLevel(logging.INFO)

    structlog.get_logger().info(
        "login",
        user={"name": "alice", "password": "hunter2"},
        token="s3cr3t",
        note="my password is hunter2",
    )

    print("internal:", internal_sio.getvalue().strip())
    print("external:", external_sio.getvalue().strip())
    print("-> 'note' shows substring matching is NOT done.")


def isolation_demo() -> None:
    section("3. Isolation: mutation in one output can't leak")

    structlog.configure(
        processors=[structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        snapshot=True,
    )

    def mutate(logger, name, event_dict):
        event_dict["user"]["name"] = "MUTATED"

        return event_dict

    from structlog.stdlib import ProcessorFormatter

    mutating_sio = StringIO()
    plain_sio = StringIO()
    mutating = logging.StreamHandler(mutating_sio)
    mutating.setFormatter(
        ProcessorFormatter(
            processors=[
                mutate,
                ProcessorFormatter.remove_processors_meta,
                structlog.processors.JSONRenderer(),
            ]
        )
    )
    plain = handler(plain_sio)
    root = logging.getLogger()
    root.handlers = [mutating, plain]
    root.setLevel(logging.INFO)

    payload = {"name": "alice", "password": "hunter2"}
    structlog.get_logger().info("ev", user=payload)

    print("mutating output:", mutating_sio.getvalue().strip())
    print("plain output:   ", plain_sio.getvalue().strip())
    print("caller object:  ", payload)
    print("-> only the mutating output changed; the rest is untouched.")


def queue_demo() -> None:
    section("4. Queue + pickle: structured snapshots survive")

    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        snapshot=True,
    )

    q: queue.Queue = queue.Queue()
    root = logging.getLogger()
    root.handlers = [structlog.stdlib.QueueHandler(q)]
    root.setLevel(logging.INFO)

    internal_sio = StringIO()
    external_sio = StringIO()
    listener = structlog.stdlib.QueueListener(
        q,
        handler(internal_sio),
        handler(external_sio, forbidden_fields={"password"}),
    )
    listener.start()
    try:
        payload = {"user": {"name": "alice", "password": "hunter2"}}
        log = structlog.get_logger().bind(payload=payload)
        log.info("queued")
        payload["user"]["password"] = "CHANGED-AFTER-QUEUE"
    finally:
        listener.stop()

    print("internal:", internal_sio.getvalue().strip())
    print("external:", external_sio.getvalue().strip())

    # Prove the payload is picklable and keeps its structure.
    record = structlog.stdlib.queue_handler_factory(queue.Queue()).prepare(
        logging.makeLogRecord(
            {"msg": {"event": "x", "nested": {"password": "p"}}}
        )
    )
    restored = pickle.loads(pickle.dumps(record))
    print("pickled msg:", restored.msg)


def error_demo() -> None:
    section("5. Unsupported data raises before any output")

    structlog.configure(
        processors=[structlog.processors.JSONRenderer()],
        snapshot=True,
    )

    cyclic: dict = {}
    cyclic["self"] = cyclic

    out = []
    root = logging.getLogger()
    root.handlers = [
        type(
            "Cap",
            (logging.Handler,),
            {"emit": lambda self, record: out.append(record)},
        )()
    ]

    try:
        structlog.get_logger().info("boom", cyclic=cyclic)
    except ValueError as e:
        print("ValueError:", e)
    print("outputs produced:", len(out))


def main() -> None:
    sync_demo()
    asyncio.run(async_demo())
    multi_output_demo()
    isolation_demo()
    queue_demo()
    error_demo()


if __name__ == "__main__":
    main()
