"""Runs one solution file against one challenge, like the UI's Run and Submit, and prints the
console output and the verdict.

    .venv/bin/python scripts/run_solution.py <challenge_dir> <solution_file>
        [--mode run|functional|submit|stress] [--language L] [--rounds K]

The language comes from the file name unless given: *.cu is CUDA, names containing "triton" or
"jax" are Triton or JAX, anything else is PyTorch. Holds the GPU lock while it runs. Useful to
check that plausible wrong solutions ("mutants") are rejected by the tests.

Modes: run (the example test), functional (example and functional tests, no timing: the default,
and it shares the GPU), submit (everything, timed, exclusive GPU), stress (--rounds extra seeds).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("challenge", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument(
        "--mode", default="functional", choices=["run", "functional", "submit", "stress"]
    )
    parser.add_argument("--language", choices=["pytorch", "triton", "cuda", "jax"])
    parser.add_argument("--rounds", type=int, default=3, help="stress rounds")
    args = parser.parse_args()
    name = args.solution.name
    guess = next((lang for lang in ("triton", "jax") if lang in name), "pytorch")
    lang = args.language or ("cuda" if name.endswith(".cu") else guess)
    extra = (str(args.rounds),) if args.mode == "stress" else ()
    result, console = run(
        args.challenge.resolve(), lang, args.mode, args.solution.read_text(), extra
    )
    print(console)
    print(f"\n==> {lang}: {result['status'] if result else 'no result (crashed)'}", end="")
    if result and result.get("runtime_ms") is not None:
        print(f" in {result['runtime_ms']:.4f} ms", end="")
    print()


if __name__ == "__main__":
    main()
