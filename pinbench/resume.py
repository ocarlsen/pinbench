"""Crash safety for a long sync run: rate-limit retry, signal handling, exit codes.

Refuses to do: keep burning through a suite after the provider has said "quota exhausted"
(retries are bounded, then the run stops and is resumable), or lose a paid output to a signal
(SIGTERM, SIGHUP and SIGINT persist run.json before the process exits).

Everything tunable about the 429 policy lives in this file. Tests inject `sleep_fn`.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
import os
import signal
import sys
import threading
import time

from . import cost as cost_mod

# Attempts per call (the first try included) and the backoff schedule: the delay before retry
# k (k = 1, 2, ...) is RATE_LIMIT_BACKOFF_BASE_S * 2 ** (k - 1), capped at RATE_LIMIT_BACKOFF_MAX_S.
# 15, 30, 60, 120 seconds by default: about four minutes of waiting before a run gives up.
RATE_LIMIT_ATTEMPTS = 5
RATE_LIMIT_BACKOFF_BASE_S = 15.0
RATE_LIMIT_BACKOFF_MAX_S = 300.0

# Exit codes owned by this module (documented in docs/commands.md).
EXIT_QUOTA_STOP = 6
STOP_QUOTA = "quota_or_rate_limit"
# A --batch-judge run whose judge batch already ended but whose arms had errors or stopped on
# the cap: the batch is paid and final, `--resume` refuses it, so these stops are NOT resumable.
FINAL_STOPS = ("arm_errors_judged", "cap_judged")


def final_stop_text(run) -> str:
    return (
        f"FINAL ({run.get('stop_reason')}): the judge batch has already ended and judged this run, so it cannot be resumed "
        "(`--resume` refuses it). Fix the arm errors and start a new run (`--reuse-incumbent` keeps the incumbent)."
    )

# Substrings of a provider error that mean quota or rate limit when no HTTP status was kept.
# Gemini RESOURCE_EXHAUSTED and OpenAI insufficient_quota both arrive with HTTP 429 as well.
_QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "insufficient_quota", "rate_limit_error")


class RateLimitExhausted(Exception):
    """A call kept returning 429 / quota exhausted after every retry. `record` is the partial
    judge record (sync judge stage) so the caller can keep what was paid for."""

    def __init__(self, message, record=None):
        super().__init__(message)
        self.record = record


class RunInterrupted(KeyboardInterrupt):
    """Raised from a signal handler when a call must be abandoned now (a second signal, or a
    signal during a batch wait). A KeyboardInterrupt so existing handlers treat it as one."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def is_rate_limited(reply) -> bool:
    if reply is None or reply.error is None:
        return False
    if reply.status_code == 429:
        return True
    return any(marker in reply.error for marker in _QUOTA_MARKERS)


def backoff_s(attempt) -> float:
    return min(RATE_LIMIT_BACKOFF_BASE_S * 2 ** (attempt - 1), RATE_LIMIT_BACKOFF_MAX_S)


def call_with_rate_limit_retry(call, price, estimate_usd, sleep_fn=None, meter=None, stop=None):
    """Run `call()` (returns a providers.Reply), retrying only while the reply is a 429 or a
    quota error. Returns (final_reply, prior_cost_usd): `prior_cost_usd` is what the failed
    attempts cost under the ordinary cost rule (`cost.actual_call_cost`: $0 for a bare 4xx,
    billed tokens when the reply carries them, the estimate when the outcome is unknown). With
    a `meter`, each failed attempt is charged to it as it happens (so the next retry's cap
    check sees it) and the caller only adds `prior_cost_usd` to the item's recorded cost.

    No retry is made once `stop()` is true (a signal is pending) or the meter has no room for
    another call of this size; the last reply is returned as is, rate-limited or not, and the
    caller decides to stop."""
    sleep_fn = sleep_fn or time.sleep
    prior = 0.0
    for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
        reply = call()
        if not is_rate_limited(reply) or attempt == RATE_LIMIT_ATTEMPTS:
            return reply, prior
        cost = cost_mod.actual_call_cost(reply, price, estimate_usd)
        cost = estimate_usd if cost is None else cost
        prior += cost
        if meter is not None:
            meter.charge(cost, cost)
        if (stop is not None and stop()) or (meter is not None and not meter.check(estimate_usd)):
            return reply, prior
        sleep_fn(backoff_s(attempt))


class SignalGuard:
    """Context manager for SIGTERM, SIGHUP and SIGINT.

    graceful=True (the arm loop): the first signal only sets `requested`; the call in flight
    is allowed to return (its tokens are paid) and the loop stops before the next call. A
    second signal abandons the in-flight call by raising RunInterrupted.
    graceful=False (waiting on a judge batch): the first signal raises RunInterrupted; the
    batch id is already on disk, so nothing is lost.

    Handlers are installed only on the main thread and restored on exit."""

    SIGNALS = tuple(s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None), getattr(signal, "SIGINT", None)) if s is not None)

    def __init__(self, graceful=True, install=True):
        self.graceful = graceful
        self.requested = None  # the first signum seen, or None
        self._install = install
        self._previous = {}

    def handle(self, signum, _frame=None):
        if self.graceful and self.requested is None:
            self.requested = signum
            sys.stderr.write(
                "finishing the call in flight, then saving; press again to abandon it (charged at its estimate)\n"
            )
            return
        if self.requested is None:
            self.requested = signum
        raise RunInterrupted(signum)

    def __enter__(self):
        if self._install and threading.current_thread() is threading.main_thread():
            for sig in self.SIGNALS:
                self._previous[sig] = signal.signal(sig, self.handle)
        return self

    def __exit__(self, *exc):
        for sig, previous in self._previous.items():
            signal.signal(sig, previous)
        self._previous = {}
        return False

    @property
    def name(self):
        return signal.Signals(self.requested).name if self.requested is not None else None


def exit_code_for_signal(name) -> int:
    return 128 + int(getattr(signal.Signals, name))


@contextmanager
def _changing_locks(parent):
    """Serialize only PID file changes, never planning, provider calls or polling.

    Guard a stable parent, not the PID file that can disappear during stale
    takeover. Closing the descriptor releases the guard even after a crash.
    """
    os.makedirs(parent, exist_ok=True)
    if os.name == "nt":
        import msvcrt
        # Windows cannot lock a directory. All writers lock the same byte.
        with open(os.path.join(parent, ".run-locks"), "a+b") as guard:
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        import fcntl
        fd = os.open(parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


class RunLock:
    """runs/NAME/run.lock holding this process's pid. A live pid refuses (two processes would
    overwrite each other's checkpoints); a dead pid is a stale lock and is taken over with a
    warning. Removed on exit. A guard against a second `--resume` of a running run, not a
    cross-machine lock."""

    def __init__(self, run_dir, refuse):
        self._dir = os.path.abspath(run_dir)
        self.path = os.path.join(self._dir, "run.lock")
        self._refuse = refuse
        self._held = None

    @staticmethod
    def _alive(pid):
        if os.name == "nt":
            # os.kill(pid, 0) would terminate a Windows process. Only wait
            # with a zero timeout, treating access denied as a live owner.
            import _winapi
            try:
                handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            except OSError as exc:
                return exc.winerror != 87  # ERROR_INVALID_PARAMETER: no such pid
            try:
                return _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0
            finally:
                _winapi.CloseHandle(handle)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def __enter__(self):
        with _changing_locks(os.path.dirname(self._dir)):
            try:
                os.mkdir(self._dir)
                self._created = True
            except FileExistsError:
                self._created = False
            if os.path.exists(self.path):
                with open(self.path) as f:
                    try:
                        pid = int(f.read().strip())
                    except ValueError:
                        pid = None
                if pid and pid > 0 and (pid == os.getpid() or self._alive(pid)):
                    self._refuse(f"run is locked by live process {pid} ({self.path})")
                print(f"warning: taking over a stale run lock ({self.path}, pid {pid})", file=sys.stderr)
                os.remove(self.path)
            try:
                with open(self.path, "x") as f:
                    f.write(str(os.getpid()))
                    self._held = os.fstat(f.fileno())
            except FileExistsError:
                self._refuse(f"run is locked ({self.path})")
        return self

    def __exit__(self, *exc):
        if self._held is not None:
            held, self._held = self._held, None
            with suppress(OSError), _changing_locks(os.path.dirname(self._dir)):
                with open(self.path, "rb") as f:
                    if not os.path.samestat(held, os.fstat(f.fileno())) or f.read() != str(os.getpid()).encode():
                        return False
                os.remove(self.path)
                if self._created:
                    os.rmdir(self._dir)  # only if empty, e.g. after a refused first create
        return False
