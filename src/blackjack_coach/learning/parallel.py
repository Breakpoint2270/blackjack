"""Spread work over processes. Used by training and by the gate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from threadpoolctl import threadpool_limits


def run[T, R](job: Callable[[T], R], tasks: Sequence[T], workers: int) -> list[R]:
    """``[job(task) for task in tasks]``, in ``workers`` processes. With one worker, right here.

    ``job`` has to be a function that can be imported by name, and tasks and results have to be picklable.
    Every process does its sums on a single thread; more would only get in each other's way.
    """
    if workers <= 1 or len(tasks) <= 1:
        with threadpool_limits(1):
            return [job(task) for task in tasks]
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(_Alone(job), tasks))


class _Alone[T, R]:
    """The job, limited to one thread for the numerical libraries it uses."""

    def __init__(self, job: Callable[[T], R]) -> None:
        self.job = job

    def __call__(self, task: T) -> R:
        with threadpool_limits(1):
            return self.job(task)
