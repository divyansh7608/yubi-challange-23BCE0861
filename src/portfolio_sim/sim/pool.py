"""Run independent jobs in worker processes. Safe under Windows "spawn": job functions must be
top-level (picklable) functions, and a failing job or a dead pool is reported, never raised."""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_isolated[A, R](
    work: Callable[[A], R],
    jobs: Mapping[str, A],
    workers: int,
    on_done: Callable[[str], None] | None = None,
) -> tuple[dict[str, R], dict[str, str]]:
    """``(results, failures)`` of ``work(jobs[name])`` per name, both in the order of ``jobs``."""
    results: dict[str, R] = {}
    failures: dict[str, str] = {}
    if jobs:
        try:
            with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
                futures = {pool.submit(work, arg): name for name, arg in jobs.items()}
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        results[name] = future.result()
                    except Exception as exc:  # noqa: BLE001 - one job must not stop the others
                        failures[name] = f"{type(exc).__name__}: {exc}"
                    if on_done is not None:
                        on_done(name)
        except Exception as exc:  # noqa: BLE001 - e.g. processes cannot be started at all
            for name in jobs:
                if name not in results:
                    failures.setdefault(name, f"{type(exc).__name__}: {exc}")
    return ({n: results[n] for n in jobs if n in results},
            {n: failures[n] for n in jobs if n in failures})


def run_with_deadline[A, R](
    work: Callable[[A], R], jobs: Mapping[str, A], workers: int, seconds: float
) -> tuple[dict[str, R], dict[str, str]]:
    """Like :func:`run_isolated`, but after ``seconds`` unfinished workers are **killed** and
    their jobs reported as failures. Jobs start in order, so put the important ones first."""
    results: dict[str, R] = {}
    failures: dict[str, str] = {}
    late = f"not finished within the {max(seconds, 0):.0f} s left in the run's time budget"
    if jobs and seconds <= 0:
        return {}, {name: late for name in jobs}
    if not jobs:
        return {}, {}
    deadline = time.monotonic() + seconds
    try:
        # leaving the ``with`` block calls terminate(), which stops anything still running
        context = multiprocessing.get_context("spawn")
        with context.Pool(max(1, min(workers, len(jobs)))) as pool:
            pending = {name: pool.apply_async(work, (arg,)) for name, arg in jobs.items()}
            for name, handle in pending.items():
                try:
                    results[name] = handle.get(max(0.0, deadline - time.monotonic()))
                except multiprocessing.TimeoutError:
                    failures[name] = late
                except Exception as exc:  # noqa: BLE001
                    failures[name] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - e.g. processes cannot be started at all
        for name in jobs:
            if name not in results:
                failures.setdefault(name, f"{type(exc).__name__}: {exc}")
    return results, failures
