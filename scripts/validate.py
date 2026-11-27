"""Checks challenges: files, metadata, statement structure, starters and editorial solutions.

    .venv/bin/python scripts/validate.py [challenge_dir ...] [--stress K] [--skip-gpu]

With no directories, checks every challenge. For each one it runs, through the real runner:
every editorial solution in solution/ (must be Accepted, and is timed against the reference),
every generated starter (must compile and must NOT pass), and with --stress K, each solution on
K extra rounds of functional tests with other seeds plus K fresh performance inputs (catches
tolerances and tie-breaks that only fail sometimes). Timed runs hold the GPU lock exclusively
(scripts/gpu_lock.py), so several validations can run at once without disturbing each other.
"""

import argparse
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.challenge_base import DIRECTIONS, SCALAR_TYPES, TENSOR_TYPES  # noqa: E402
from core.starters import LANGUAGES, starters  # noqa: E402
from scripts.gpu_lock import gpu_lock  # noqa: E402

PYTHON = str(ROOT / ".venv" / "bin" / "python")
SOLUTION_FILES = {
    "pytorch": "solution.pytorch.py",
    "triton": "solution.triton.py",
    "cuda": "solution.cu",
    "jax": "solution.jax.py",
}
TAGS = {
    # families
    "Foundations",
    "Dynamic Programming",
    "Policy Gradient",
    "Distributional",
    "Replay",
    "Offline RL",
    "LLM RL",
    "MCTS",
    "Model-Based",
    "Environments",
    "Multi-Agent",
    # algorithms
    "REINFORCE",
    "Actor-Critic",
    "TRPO",
    "PPO",
    "IMPALA",
    "Q-Learning",
    "DQN",
    "Double DQN",
    "DDPG",
    "TD3",
    "SAC",
    "Behavior Cloning",
    "AWR",
    "AWAC",
    "IQL",
    "CQL",
    "TD3+BC",
}
REQUIRED_SECTIONS = ["Implementation Requirements", "Constraints"]


class Report:
    def __init__(self, folder):
        self.folder = folder
        self.errors, self.notes = [], []

    def error(self, text):
        self.errors.append(text)

    def note(self, text):
        self.notes.append(text)


def load(folder):
    spec = importlib.util.spec_from_file_location(
        f"challenge_{folder.name}", folder / "challenge.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Challenge(device="cpu")


def static_checks(folder, rep):
    """Everything that needs no GPU. Returns the signature, or None if the challenge is unusable."""
    m = re.fullmatch(r"(\d+)_[a-z0-9_]+", folder.name)
    if not m or folder.parent.name not in ("easy", "medium", "hard"):
        rep.error("folder must be challenges/<easy|medium|hard>/<id>_<snake_case_name>")
    for f in ("challenge.py", "challenge.html", "editorial.html", "solution/solution.pytorch.py"):
        if not (folder / f).exists():
            rep.error(f"missing {f}")
    try:
        ch = load(folder)
        signature = ch.get_solve_signature()
    except Exception as e:
        rep.error(f"challenge.py fails to load: {type(e).__name__}: {e}")
        return None

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 +\-]*", ch.name or ""):
        rep.error(f"name {ch.name!r}: letters, digits, spaces and hyphens only")
    if not ch.tags or set(ch.tags) - TAGS:
        rep.error(f"tags {ch.tags!r} must be a non-empty subset of {sorted(TAGS)}")
    for name, (t, d) in signature.items():
        if t not in TENSOR_TYPES and t not in SCALAR_TYPES:
            rep.error(f"signature {name}: unknown type {t!r}")
        if d not in DIRECTIONS:
            rep.error(f"signature {name}: unknown direction {d!r}")
        if t in SCALAR_TYPES and d != "in":
            rep.error(f"signature {name}: scalars can only be inputs")
    if not any(d in ("out", "inout") for _, d in signature.values()):
        rep.error("signature has no output")
    params = list(inspect.signature(ch.reference_impl).parameters)
    if params != list(signature):
        rep.error(f"reference_impl parameters {params} differ from the signature {list(signature)}")

    try:
        tests = [
            ch.generate_example_test(),
            *ch.generate_functional_test(),
            ch.generate_performance_test(),
        ]
    except Exception as e:
        rep.error(f"generating tests on the CPU fails: {type(e).__name__}: {e}")
        tests = []
    for i, test in enumerate(tests):
        if set(test) != set(signature):
            rep.error(f"test {i} keys {sorted(test)} differ from the signature")
            break
    rep.note(f"{len(tests) - 2} functional tests")

    statement = (
        (folder / "challenge.html").read_text() if (folder / "challenge.html").exists() else ""
    )
    if not statement.lstrip().startswith("<p>"):
        rep.error("challenge.html must start with a <p> description")
    for section in REQUIRED_SECTIONS:
        if f"<h2>{section}</h2>" not in statement:
            rep.error(f"challenge.html lacks <h2>{section}</h2>")
    if not re.search(r"<h2>Examples?</h2>", statement):
        rep.error("challenge.html lacks <h2>Example</h2>")
    if "Performance is measured with" not in statement:
        rep.error("challenge.html constraints lack the 'Performance is measured with' bullet")
    if re.search(r"<h1|<script", statement):
        rep.error("challenge.html must not contain <h1> or <script>")
    editorial = (
        (folder / "editorial.html").read_text() if (folder / "editorial.html").exists() else ""
    )
    if editorial and ("<h2>Hints</h2>" not in editorial or "<details>" not in editorial):
        rep.error("editorial.html must open with <h2>Hints</h2> and <details> hints")
    if re.search(r"<h1|<script", editorial):
        rep.error("editorial.html must not contain <h1> or <script>")

    for lang, code in starters(signature, folder).items():
        if lang != "cuda":
            try:
                compile(code, f"starter ({lang})", "exec")
            except SyntaxError as e:
                rep.error(f"{lang} starter does not parse: {e}")
    return signature


def run(folder, lang, mode, code, extra=()):
    """Runs the runner; returns (result event or None, console text). Timed and large runs
    (submit, stress) hold the GPU lock exclusively; small correctness runs share it."""
    with (
        gpu_lock(shared=mode in ("run", "functional")),
        tempfile.TemporaryDirectory(prefix="leetrl-validate-") as tmp,
    ):
        solution = Path(tmp) / LANGUAGES[lang][1]
        solution.write_text(code)
        proc = subprocess.run(
            [PYTHON, "-u", str(ROOT / "runner.py"), str(folder), lang, mode, str(solution), *extra],
            capture_output=True,
            text=True,
            errors="replace",
            cwd=tmp,
            timeout=900,
        )
    result, lines = None, []
    for line in proc.stdout.split("\n"):  # not splitlines(): it also splits at \x1e
        text, is_event, payload = line.partition("\x1e")
        if text:
            lines.append(text)
        if is_event:
            event = json.loads(payload)
            if event["type"] == "result":
                result = event
            elif event.get("text"):
                lines.append(event["text"])
    if proc.stderr.strip():
        lines.append(proc.stderr.strip())
    return result, "\n".join(lines)


def gpu_checks(folder, signature, rep, stress):
    baseline = None
    for lang, file in SOLUTION_FILES.items():
        path = folder / "solution" / file
        if not path.exists():
            continue
        result, console = run(
            folder, lang, "submit", path.read_text(), () if baseline else ("--baseline",)
        )
        status = result["status"] if result else "no result"
        if status != "Accepted":
            rep.error(f"{lang} solution: {status}\n" + indent(console))
            continue
        baseline = baseline or result.get("baseline_ms")
        speedup = f", {baseline / result['runtime_ms']:.1f}x the reference" if baseline else ""
        rep.note(f"{lang} solution: Accepted in {result['runtime_ms']:.4f} ms{speedup}")
        if lang == "pytorch":
            rep.note(
                f"performance test: {result['perf_test_mb']} MB of tensors, "
                f"peak {result['peak_gpu_mb']} MB allocated by torch"
            )
            if result["perf_test_mb"] > 1024 or result["peak_gpu_mb"] > 4096:
                rep.error("performance test too large: keep tensors <= 1 GB and peak <= 4 GB")
        if stress:
            result, console = run(folder, lang, "stress", path.read_text(), (str(stress),))
            status = result["status"] if result else "no result"
            if status != "Stress Passed":
                rep.error(f"{lang} solution fails --stress {stress}: {status}\n" + indent(console))
    if baseline:
        rep.note(f"reference: {baseline:.4f} ms")
        if baseline > 2000:
            rep.error("the reference takes over 2 s per performance run; vectorize it more")

    for lang, code in starters(signature, folder).items():
        result, console = run(folder, lang, "run", code)
        status = result["status"] if result else "no result"
        if status in ("Example Passed", "Compile Error") or result is None:
            rep.error(
                f"{lang} starter: {status} (it must compile and run, but not pass)\n"
                + indent(console)
            )


def indent(text, limit=40):
    lines = text.splitlines()[-limit:]
    return "\n".join("      " + line for line in lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="*", type=Path)
    parser.add_argument("--stress", type=int, default=0, metavar="K")
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()
    folders = [d.resolve() for d in args.dirs] or sorted(
        p.parent for p in (ROOT / "challenges").glob("*/*/challenge.py")
    )
    failed = 0
    for folder in folders:
        rep = Report(folder)
        signature = static_checks(folder, rep)
        if signature is not None and not args.skip_gpu and not rep.errors:
            gpu_checks(folder, signature, rep, args.stress)
        failed += bool(rep.errors)
        print(f"{'FAIL' if rep.errors else 'ok  '} {folder.relative_to(ROOT)}")
        for note in rep.notes:
            print(f"     {note}")
        for error in rep.errors:
            print(f"   ✗ {error}")
    print(f"\n{len(folders) - failed}/{len(folders)} challenges passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
