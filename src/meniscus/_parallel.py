"""CPU thread budget, and independent samples worked on side by side in a bounded crew of processes."""
from __future__ import annotations

import contextlib
import functools
import multiprocessing as mp
import multiprocessing.connection
import os
import signal
import sys
import threading
import warnings
from typing import Any, Callable, Iterator

import numpy as np
import torch


def _thread_limit() -> int | None:
    """The most threads that can run at once here, if that is fewer than the processors that torch sees: ``OMP_THREAD_LIMIT``, or the share of time that a container gets.

    PyTorch's CPU ``torch.sparse.mm`` divides rows among ``torch.get_num_threads()``: with more than ``OMP_THREAD_LIMIT`` fewer run
    than PyTorch expects, and rows of the output silently stay zero.  In a container that may use 7 of 8 processors, 8 threads
    spend their time waiting for the one that is held back, many times what they work.
    """
    limits = []
    raw = os.environ.get("OMP_THREAD_LIMIT", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        limits.append(int(raw))
    share = _container_share()
    if share is not None:
        limits.append(max(1, int(share)))
    return min(limits, default=None)


def _first_line(path: str) -> str:
    with open(path) as f:
        return f.readline()


@functools.lru_cache(maxsize=1)                                                # asked before every block of cells
def _container_share() -> float | None:
    """How many processors' time the control groups of this process allow (Linux; None: no limit)."""
    shares = []
    try:
        with open("/proc/self/cgroup") as f:
            groups = [line.rstrip("\n").split(":", 2) for line in f]
    except OSError:
        return None
    for _, kinds, path in groups:
        root = "/sys/fs/cgroup" if not kinds else "/sys/fs/cgroup/cpu" if "cpu" in kinds.split(",") else None
        while root is not None:                                                # a limit of any group above holds, too
            try:
                if kinds:
                    quota, period = (_first_line(f"{root}{path}/cpu.cfs_{name}_us") for name in ("quota", "period"))
                else:
                    quota, period = _first_line(f"{root}{path}/cpu.max").split()
                if quota.strip() not in ("max", "-1"):
                    shares.append(int(quota) / int(period))
            except (OSError, ValueError):
                pass                                                           # this group sets none, or does not show here
            if path in ("", "/"):
                break
            path = path.rsplit("/", 1)[0] or "/"
    return min(shares, default=None)


@contextlib.contextmanager
def thread_budget(n_threads: int | None) -> Iterator[None]:
    """Let torch use ``n_threads`` CPU threads (at least one, and no more than can run at once) inside, and restore afterwards."""
    limit = _thread_limit()
    before = torch.get_num_threads()
    target = before if n_threads is None else max(1, int(n_threads))
    if limit is not None:
        target = min(target, limit)
    if target != before:
        torch.set_num_threads(target)
    try:
        yield
    finally:                                                                   # also what is set inside
        if torch.get_num_threads() != before:
            torch.set_num_threads(before)


def budgeted(blocks: Iterator, n_threads: int | None) -> Iterator:
    """Take every block of an iterator under the thread budget; the caller's own work in between keeps its threads."""
    blocks = iter(blocks)
    while True:
        with thread_budget(n_threads):
            block = next(blocks, None)
        if block is None:
            return
        yield block


def sample_workers(n_samples: int, mat: Any) -> int:
    """How many processes share the samples: never more than samples, threads or processors; 1 means in this process.

    Needs ``fork``, which shares the counts without a copy. Not used on macOS, whose system libraries do not survive it, nor for
    counts on disk, since an open HDF5 file must not be read by two processes, nor inside a daemon, which may have no children.
    """
    if (
        n_samples < 2
        or mat.device.type != "cpu"
        or not mat._is_csr
        or sys.platform == "darwin"
        or "fork" not in mp.get_all_start_methods()
        or mp.current_process().daemon
    ):
        return 1
    return max(1, min(n_samples, torch.get_num_threads(), os.cpu_count() or 1))


def _crew_member(conn, work: Callable[[int], Any], threads: int, others: list) -> None:
    """Work on one sample after the other until the pipe closes."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent ends its crew itself
    for other in others:
        other.close()

    def run() -> None:
        torch.set_num_threads(threads)
        while True:
            try:
                sample = conn.recv()
            except EOFError:
                return
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    good, result = True, work(sample)
                except Exception as exc:
                    good, result = False, exc
            told = [(str(w.message), w.category) for w in caught]
            try:
                conn.send((good, result, told))
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:  # what cannot be pickled is told in words
                conn.send((False, RuntimeError(f"sample {sample}: {result!r} ({exc})"), told))

    # A fresh thread starts an OpenMP team of its own. The one the main thread had before the fork has no threads left to answer.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join()


def map_samples(work: Callable[[int], Any], n_samples: int, mat: Any) -> Iterator[Any]:
    """``work(0), work(1), ...`` in order: side by side where ``sample_workers`` allows it, else one by one as they are asked for.

    ``work`` must return what it found (numpy arrays): what it writes elsewhere is lost with its process. The threads are divided
    among the processes. If one dies (out of memory, most likely), its sample is done again here.
    """
    workers = sample_workers(n_samples, mat)
    if workers < 2:
        yield from map(work, range(n_samples))
        return
    ctx, threads = mp.get_context("fork"), max(1, torch.get_num_threads() // workers)
    crew: dict = {}
    busy: dict = {}
    ready: dict = {}
    waiting = iter(range(n_samples))

    def give(conn) -> None:
        sample = next(waiting, None)
        if sample is not None:
            busy[conn] = sample
            try:
                conn.send(sample)
            except OSError:
                pass  # its death is noticed where its answer is read

    try:
        for _ in range(workers):
            here, there = ctx.Pipe()
            process = ctx.Process(target=_crew_member, args=(there, work, threads, [*crew, here]), daemon=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # Python warns of any fork beside threads; see _crew_member
                process.start()
            there.close()
            crew[here] = process
            give(here)
        for sample in range(n_samples):
            while sample not in ready:
                if not busy:
                    ready[sample] = (True, work(next(waiting)), [])  # nobody is left
                    break
                for conn in mp.connection.wait(list(busy)):
                    done = busy.pop(conn)
                    try:
                        ready[done] = conn.recv()
                    except (EOFError, OSError):
                        warnings.warn(f"A worker process died on sample {done}; the sample is done again in the main process.", UserWarning, stacklevel=3)
                        ready[done] = (True, work(done), [])
                        continue
                    give(conn)
            good, result, told = ready.pop(sample)
            for message, category in told:
                warnings.warn(message, category, stacklevel=3)
            if not good:
                raise result
            yield result
    finally:
        for conn, process in crew.items():
            if conn in busy:
                process.terminate()
            conn.close()
        for process in crew.values():
            process.join()


def doublets_by_sample(score: Callable[..., dict], mat: Any, phi_s: torch.Tensor, spec_state: dict, sample_starts: np.ndarray, n_samples: int, G: int, **options: Any) -> dict:
    """``score`` (a doublet scorer) applied to every sample by itself, side by side, and its results put together."""
    n = int(sample_starts[-1])
    found = {"doublet_prob": torch.zeros(n, dtype=torch.float32), "log_bf": torch.zeros(n, dtype=torch.float32), "pi_d_batch": torch.zeros(n_samples, dtype=torch.float32)}

    def one(s: int) -> dict:
        a, b = int(sample_starts[s]), int(sample_starts[s + 1])
        out = score(mat, phi_s[s:s + 1], spec_state, np.array([a, b]), 1, G, **options)
        return {name: (out[name] if name == "pi_d_batch" else out[name][a:b]).numpy() for name in found}

    for s, out in enumerate(map_samples(one, n_samples, mat)):
        rows = slice(int(sample_starts[s]), int(sample_starts[s + 1]))
        for name, value in out.items():
            found[name][slice(s, s + 1) if name == "pi_d_batch" else rows] = torch.from_numpy(value)
    return found
