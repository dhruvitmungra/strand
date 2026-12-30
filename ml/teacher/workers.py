"""Shares work between GPUs."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar

from .klein import Log, Painter

Item = TypeVar("Item")

#: Failures in a row before giving up. One bad picture should not end a long run.
MAX_FAILURES = 3


def share(
    items: Iterable[Item],
    painters: Sequence[Painter],
    make: Callable[[Painter, Item], None],
    deadline: float,
    log: Log,
) -> bool:
    """Runs `make` for each item, one at a time per painter.

    Returns False if time ran out first.
    """
    source = iter(items)
    lock = threading.Lock()
    failures: list[Exception] = []
    finished = threading.Event()

    def run(painter: Painter) -> None:
        while time.monotonic() < deadline and len(failures) < MAX_FAILURES:
            with lock:
                try:
                    item = next(source)
                except StopIteration:
                    finished.set()
                    return
            try:
                make(painter, item)
            except Exception as error:
                with lock:
                    failures.append(error)
                    log(f"One picture failed: {error}")
            else:
                with lock:
                    failures.clear()

    threads = [threading.Thread(target=run, args=(painter,)) for painter in painters]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if len(failures) >= MAX_FAILURES:
        raise RuntimeError(f"Stopped after {MAX_FAILURES} failures in a row") from failures[-1]
    return finished.is_set()
