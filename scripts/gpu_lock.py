"""A shared/exclusive lock on the GPU, for work that must not disturb timings or run out of memory.

    .venv/bin/python scripts/gpu_lock.py [--shared] -- <command> [args...]

Exclusive holders (timing runs, benchmarks, large-memory experiments) run alone. Shared holders
(small correctness checks) run alongside each other, but never during an exclusive hold. A
turnstile (a second lock taken briefly by everyone) makes new shared holders queue behind a
waiting exclusive one, so exclusive work cannot be starved.
"""

import contextlib
import fcntl
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / ".gpu.lock"
TURNSTILE = ROOT / ".gpu.turnstile"


@contextlib.contextmanager
def gpu_lock(shared=False, quiet=False):
    with open(TURNSTILE, "a") as turnstile, open(LOCK, "a") as lock:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(turnstile, fcntl.LOCK_EX)
        try:
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            if not quiet:
                print(
                    "(waiting for the GPU lock: other GPU work is running)",
                    file=sys.stderr,
                    flush=True,
                )
            fcntl.flock(lock, mode)
        fcntl.flock(turnstile, fcntl.LOCK_UN)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    args = sys.argv[1:]
    shared = args[:1] == ["--shared"]
    args = args[1:] if shared else args
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        sys.exit(__doc__)
    with gpu_lock(shared):
        sys.exit(subprocess.call(args))


if __name__ == "__main__":
    main()
