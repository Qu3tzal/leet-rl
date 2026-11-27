"""Runs one solution against one challenge on the local GPU.

Usage: runner.py <challenge_dir> <pytorch|cuda|jax> <run|submit> <solution_file> [--baseline]
       runner.py <challenge_dir> <language> functional <solution_file>   (no timing)
       runner.py <challenge_dir> <language> stress <solution_file> <rounds>

Spawned by server.py (and scripts/validate.py), one process per Run/Submit. Lines on stdout
starting with \\x1e are JSON events for the UI; everything else is the solution's own output.
With --baseline, a successful Submit also times the challenge's reference implementation, so the
UI can show the speedup over it.
"""

import contextlib
import ctypes
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

WARMUP_RUNS = 2
TIMED_RUNS = 15
TRACED_RUNS = 3

challenge_dir, lang, mode, solution_path = sys.argv[1:5]
challenge_dir, solution_path = Path(challenge_dir), Path(solution_path).resolve()
time_baseline = "--baseline" in sys.argv[5:]


def emit(**event):
    sys.stdout.write("\x1e" + json.dumps(event) + "\n")
    sys.stdout.flush()


def log(text="", cls=""):
    emit(type="log", text=text, cls=cls)


def finish(status, **extra):
    emit(type="result", status=status, **extra)
    sys.stdout.flush()
    os._exit(0)


# ---------------------------------------------------------------- compile (CUDA)
if lang == "cuda":
    from core import toolchain

    nvcc = toolchain.nvcc()
    cap = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    so_path = solution_path.with_suffix(".so")
    cmd = [nvcc, "-O3", "-shared", "-Xcompiler", "-fPIC", "-o", str(so_path), str(solution_path)]
    if cap:
        cmd.insert(1, f"-arch=sm_{cap.replace('.', '')}")
    lib_dir = Path(nvcc).resolve().parent.parent / "lib64"
    if lib_dir.is_dir():
        cmd += ["-Xlinker", f"-rpath,{lib_dir}"]
    log(f"Compiling {solution_path.name}...", "dim")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=solution_path.parent)
    output = (proc.stdout + proc.stderr).replace(str(solution_path.parent) + "/", "").rstrip()
    if output:
        log(output, "err" if proc.returncode else "warn")
    if proc.returncode:
        finish("Compile Error")
    log(f"Compiled in {time.perf_counter() - t0:.2f}s", "dim")

# ---------------------------------------------------------------- load challenge
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # let JAX share the GPU with torch
# On RTX 30/40-series GPUs, cuBLAS/cuDNN (torch) and XLA (JAX) silently use TF32 for float32
# matmuls and convolutions, which is only ~1e-3 accurate. Tolerances assume true float32.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # today's default, minus its warning

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # makes `core` importable
from core.challenge_base import (  # noqa: E402
    SCALAR_TYPES,
    TENSOR_TYPES,
    fill_garbage,
    materialize,
)

spec = importlib.util.spec_from_file_location("challenge", challenge_dir / "challenge.py")
challenge_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(challenge_module)
ch = challenge_module.Challenge()
DEVICE = ch.device

signature = ch.get_solve_signature()
out_names = [n for n, (_, direction) in signature.items() if direction in ("out", "inout")]


def prepare(test):
    """Materializes a test and checks it against the signature (a mismatch is a challenge bug)."""
    test = materialize(test, DEVICE)
    for name, (t, _) in signature.items():
        v = test[name]
        if t in TENSOR_TYPES:
            dtype = TENSOR_TYPES[t][0]
            assert torch.is_tensor(v) and v.dtype == dtype, f"challenge bug: {name} must be {dtype}"
            test[name] = v.contiguous()
        else:
            test[name] = SCALAR_TYPES[t][2](v)
    return test


def clone_test(test):
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in test.items()}


def solution_args(test):
    """A private copy of the inputs for the solution, with garbage in its "out" buffers."""
    args = clone_test(test)
    for name, (t, direction) in signature.items():
        if direction == "out":
            fill_garbage(args[name])
    return args


def call_reference(args):
    """Runs the reference implementation on `args` in place. Returns (outputs, seconds)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ch.reference_impl(**args)
    torch.cuda.synchronize()
    return {n: args[n] for n in out_names}, time.perf_counter() - t0


def run_reference(test):
    return call_reference(clone_test(test))[0]


# ---------------------------------------------------------------- load solution
if lang == "cuda":
    lib = ctypes.CDLL(str(so_path))
    libc = ctypes.CDLL(None)
    try:
        c_solve = lib.solve
    except AttributeError:
        log('No `solve` symbol found. It must be declared as: extern "C" void solve(...)', "err")
        finish("Compile Error")
    c_solve.restype = None
    c_solve.argtypes = [
        ctypes.c_void_p if t in TENSOR_TYPES else SCALAR_TYPES[t][0] for t, _ in signature.values()
    ]

    def call_solution(test):
        """Runs solve on `test` in place. Returns (outputs, seconds)."""
        args = [
            test[name].data_ptr() if t in TENSOR_TYPES else test[name]
            for name, (t, _) in signature.items()
        ]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c_solve(*args)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        libc.fflush(None)
        return {n: test[n] for n in out_names}, dt

else:
    if lang == "jax":
        import jax

        if jax.devices()[0].platform != "gpu":
            log("Warning: JAX is not using the GPU (running on CPU).", "warn")
    namespace = {"__name__": "solution", "__file__": str(solution_path)}
    # A real file name, so that inspect.getsource (used by @triton.jit) can find the code.
    exec(compile(solution_path.read_text(), str(solution_path), "exec"), namespace)
    solve = namespace.get("solve")
    if not callable(solve):
        log("No `solve` function found in the solution.", "err")
        finish("Runtime Error")

    if lang == "pytorch":

        def call_solution(test):
            args = [test[name] for name in signature]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            solve(*args)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            return {n: test[n] for n in out_names}, dt

    else:

        def to_torch(x):
            try:
                return torch.from_dlpack(x)
            except Exception:
                return torch.as_tensor(np.asarray(x), device=DEVICE)

        def call_solution(test):
            # JAX is functional: inputs go in, outputs are returned instead of written in place.
            args = []
            for name, (_, direction) in signature.items():
                if direction == "out":
                    continue
                v = test[name]
                args.append(jax.dlpack.from_dlpack(v) if torch.is_tensor(v) else v)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = jax.block_until_ready(solve(*args))
            dt = time.perf_counter() - t0
            results = list(result) if isinstance(result, (tuple, list)) else [result]
            if len(results) != len(out_names) or any(r is None for r in results):
                raise ValueError(
                    f"solve must return {len(out_names)} array(s) ({', '.join(out_names)}), "
                    f"got {'None' if result is None else len(results)}"
                )
            return {n: to_torch(r) for n, r in zip(out_names, results)}, dt


# ---------------------------------------------------------------- checking / display
def fmt(v):
    if torch.is_tensor(v):
        if v.numel() > 200:
            return f"<tensor shape={tuple(v.shape)} dtype={str(v.dtype).replace('torch.', '')}>"
        if v.dtype == torch.bfloat16:
            v = v.float()
        return np.array2string(
            v.detach().cpu().numpy(), precision=4, separator=", ", floatmode="maxprec"
        )
    return repr(v)


def show(title, values):
    log(title, "head")
    for name, v in values.items():
        prefix = f"  {name} = "
        log(prefix + fmt(v).replace("\n", "\n" + " " * len(prefix)))


def check(test, show_io, fail_label=None):
    """Runs one test. Returns None on success, else an error description."""
    expected = run_reference(test)
    inputs = {n: test[n] for n, (_, d) in signature.items() if d != "out"}
    if show_io:
        show("Input:", inputs)
    got, _ = call_solution(solution_args(test))
    error = ch.check(test, got, expected)
    if error and fail_label:
        log(fail_label, "err")
    small = all(not torch.is_tensor(v) or v.numel() <= 200 for v in test.values())
    if show_io or (error and small):
        if not show_io:
            show("Input:", inputs)
        show("Output:", got)
        show("Expected:", expected)
    return error


@contextlib.contextmanager
def quiet_stderr():
    """Mutes fd 2: the profiler writes "profiler_start/stop" log lines there on every use."""
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def record_trace():
    """Profiles a few extra runs of the performance test, after the timed ones so the profiler
    cannot skew the score. Returns the path of a Chrome-format trace (for Perfetto), or None."""
    from torch.profiler import ProfilerActivity, profile, record_function

    path = solution_path.with_name("trace.json")
    try:
        tests = [solution_args(prepare(ch.generate_performance_test())) for _ in range(TRACED_RUNS)]
        torch.cuda.synchronize()
        # Kineto hooks CUDA through CUPTI, so GPU kernels show up for all languages.
        with quiet_stderr():
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for i, test in enumerate(tests, 1):
                    with record_function(f"solve (run {i})"):
                        call_solution(test)
            prof.export_chrome_trace(str(path))
    except Exception as e:
        log(f"Could not record a performance trace: {type(e).__name__}: {e}", "warn")
        return None
    log("Performance trace recorded (Submissions tab → Trace)", "dim")
    return str(path)


def time_runs(call):
    """Median milliseconds of `call` over fresh performance inputs, plus all timed runs."""
    times = []
    for i in range(WARMUP_RUNS + TIMED_RUNS):
        test = solution_args(prepare(ch.generate_performance_test()))
        _, dt = call(test)
        if i >= WARMUP_RUNS:
            times.append(dt * 1000)
        del test
    return statistics.median(times), times


def fmt_ms(ms):
    return f"{ms:.4f} ms" if ms < 10 else f"{ms:.2f} ms"


# ---------------------------------------------------------------- main
def main():
    gpu = torch.cuda.get_device_name(0)
    if mode == "run":
        log(f"Running example test on {gpu}...", "dim")
        torch.manual_seed(0)
        error = check(prepare(ch.generate_example_test()), show_io=True)
        if error:
            log(error, "err")
            finish("Wrong Answer")
        finish("Example Passed")

    if mode == "stress":  # scripts/validate.py --stress K: other seeds, many fresh inputs
        rounds = int(sys.argv[5])
        for k in range(1, rounds + 1):
            torch.manual_seed(10**6 + k)  # generators may draw real tensors too
            tests = ch.generate_functional_test()
            for i, test in enumerate(tests, 1):
                torch.manual_seed(1000 * k + 7919 * i)
                error = check(
                    prepare(test), show_io=False, fail_label=f"Round {k}, test {i} failed"
                )
                if error:
                    log(error, "err")
                    finish("Wrong Answer")
            torch.manual_seed(k)
            test = prepare(ch.generate_performance_test())
            error = ch.check(test, call_solution(solution_args(test))[0], run_reference(test))
            if error:
                log(f"Round {k}, performance test failed: {error}", "err")
                finish("Wrong Answer")
            del test
        finish("Stress Passed")

    torch.manual_seed(1000)  # generators may draw real tensors too
    tests = ch.generate_functional_test()  # the first one is the example
    log(f"Running {len(tests)} functional tests on {gpu}...", "dim")
    for i, test in enumerate(tests, 1):
        torch.manual_seed(1000 + i)  # random specs are the same on every submission
        label = f"Functional test {i}/{len(tests)} failed"
        error = check(prepare(test), show_io=False, fail_label=label)
        if error:
            log(error, "err")
            finish("Wrong Answer", passed=i - 1, total=len(tests))
    log(f"Functional tests: {len(tests)}/{len(tests)} passed", "ok")
    if mode == "functional":
        finish("Functional Passed", passed=len(tests), total=len(tests))

    torch.manual_seed(int(time.time()))
    test = prepare(ch.generate_performance_test())
    input_mb = sum(v.nbytes for v in test.values() if torch.is_tensor(v)) / 2**20
    error = ch.check(test, call_solution(solution_args(test))[0], run_reference(test))
    if error:
        log("Performance test produced a wrong result", "err")
        log(error, "err")
        finish("Wrong Answer", passed=len(tests), total=len(tests))
    del test

    log(f"Running performance test ({WARMUP_RUNS} warmup + {TIMED_RUNS} timed runs)...", "dim")
    median, times = time_runs(call_solution)
    log(
        f"Performance: median {fmt_ms(median)}  (min {fmt_ms(min(times))}, "
        f"max {fmt_ms(max(times))}, {TIMED_RUNS} runs)",
        "ok",
    )
    result = {"runtime_ms": median, "times_ms": times, "perf_test_mb": round(input_mb, 1)}
    if time_baseline:
        log("Timing the reference implementation (once per challenge version)...", "dim")
        result["baseline_ms"] = time_runs(call_reference)[0]
        log(f"Reference implementation: median {fmt_ms(result['baseline_ms'])}", "dim")
    result["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    finish("Accepted", passed=len(tests), total=len(tests), trace=record_trace(), **result)


try:
    main()
except Exception as e:
    tb = traceback.format_exc()
    # Keep only the frames from the user's code; the harness frames are noise.
    marker = f'File "{solution_path}"'
    if marker in tb:
        tb = "Traceback (most recent call last):\n  " + tb[tb.index(marker) :]
        tb = tb.replace(marker, f'File "{solution_path.name}"')
    else:
        tb = f"{type(e).__name__}: {e}"
    log(tb.rstrip(), "err")
    finish("Runtime Error")
