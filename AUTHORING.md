# Writing a LeetRL challenge

A challenge is one hot path of a real RL algorithm: small enough to state precisely, big enough
that a naive implementation is clearly slower than a good one. The user writes `solve`; the runner
checks it against your reference on the functional tests, then times it on the performance test
and reports the speedup over the reference. The editorial then teaches the optimized approach.

The gold-standard example is
[`challenges/medium/10_generalized_advantage_estimation`](challenges/medium/10_generalized_advantage_estimation).
Read all of its files before writing a new challenge, and match its structure and tone.

## Layout

```
challenges/<easy|medium|hard>/<id>_<snake_case_name>/
├── challenge.py          # Challenge class: signature, reference, tests
├── challenge.html        # the statement (HTML fragment)
├── editorial.html        # hints, then the optimized approach (HTML fragment)
├── solution/
│   ├── solution.pytorch.py   # required
│   ├── solution.triton.py    # expected (Triton or CUDA, ideally both)
│   ├── solution.cu           # expected
│   └── solution.jax.py       # optional
└── starter/              # optional overrides; starters are generated from the signature
```

## challenge.py

```python
from core.challenge_base import ChallengeBase, Empty, Normal  # plus Uniform, Integers, Bernoulli, Constant

class Challenge(ChallengeBase):
    name = "Generalized Advantage Estimation"  # letters, digits, spaces, hyphens; becomes the URL
    tags = ["PPO", "Policy Gradient"]          # from the tag list below
    atol = 1e-4                                # justify tolerances in a comment
    rtol = 1e-4

    def reference_impl(self, ...): ...         # same parameters as solve, writes outputs in place
    def get_solve_signature(self): ...         # {"param": (type, direction)}, in solve's order
    def generate_example_test(self): ...       # the first example of challenge.html
    def generate_functional_test(self): ...    # list of tests
    def generate_performance_test(self): ...   # one large test (called once per timed run)
    def check(self, test, got, expected): ...  # optional, see "Discrete outputs" below
```

**Signature types** (`core/challenge_base.py`): tensors are `"float32*"`, `"float16*"`,
`"bfloat16*"`, `"int32*"`, `"int64*"`, `"uint8*"`, `"bool*"`; scalars are `"int"`, `"int64"`,
`"float"`. Directions are `"in"`, `"out"` (write-only: the runner fills it with NaN or garbage
before calling the solution, so every element must be written) and `"inout"` (updated in place,
e.g. running statistics). Scalars are always `"in"`. Prefer `int32` over `int64`: JAX runs without
64-bit types by default.

**Tests** are dicts from parameter name to value: real tensors (`torch.tensor(..., device=self.device)`),
lazy random specs (`Normal((T, N))`, `Uniform(...)`, `Integers(shape, low, high)`,
`Bernoulli(shape, p, dtype="uint8")`, `Constant(...)`) and Python scalars, with `Empty(shape, dtype)`
for outputs. The runner seeds the RNG before materializing each functional test, so lazy specs are
reproducible. Generators must use `self.device`, never a hard-coded `"cuda"`. A generator may build
real tensors itself (for constrained inputs, such as valid probability distributions or inputs kept
away from a threshold); keep that fast, because the performance test is regenerated for every run.

**The reference implementation**
- asserts shapes and dtypes, then computes the answer clearly and correctly. It is the definition,
  not a competitor: plain vectorized PyTorch, with a Python loop over time where the algorithm is
  sequential. It must take under 2 s per performance run.
- computes in **float64** whenever accumulation order matters (scans, long sums, iterative
  methods) and writes the result into the float32 outputs. Then any careful float32 solution is
  within its own rounding error of the truth, whatever order it sums in.
- never uses randomness. If the algorithm samples (exploration noise, Gumbel noise, minibatch
  permutations), the random numbers are inputs.

**Functional tests** (typically 10&ndash;16): the example; minimal sizes (1 element, one step,
one environment); every parameter at its endpoints (gamma = 0 and 1, epsilon = 0, clip at the
boundary...); all-zero and negative inputs; non-power-of-two shapes that leave block tails; one
realistic size; and **targeted cases for the plausible bugs** of this algorithm, each with a comment
saying which mistake it catches (wrong done/terminal convention, missing mask, off-by-one in a
circular buffer, forgetting a stop-gradient term, l == u in a projection...). At least one small
case must be checked against values you computed independently (by hand or in a separate float64
script), and those values must appear in a comment or the statement.

**Tolerances**: as tight as the arithmetic allows, never loose enough to accept a wrong index, a
missing term or a wrong mask. Elementwise float32 math: 1e-5. Reductions and scans over thousands
of terms, transcendental-heavy math: 1e-4. bf16/fp16 inputs: justify. Integer outputs are compared
exactly.

**Discrete outputs** (argmax, sampled indices, top-k membership, threshold crossings): two
implementations can legitimately disagree when two candidates are within rounding error. Either
make near-ties impossible by construction (integer-valued inputs, generators that keep a margin), or
override `check(test, got, expected)` to accept any answer that is optimal to within a small
epsilon, recomputing scores in float64 from `test`. State the tie-breaking rule in the statement
(lowest index wins). `core.challenge_base.compare(name, got, expected, atol, rtol)` is the default
per-output comparison, reusable inside a custom `check`.

**Performance test**: sized so the optimization matters on a modern GPU, typically 100 MB&ndash;1 GB
moved for memory-bound kernels, or enough sequential steps that launch overhead dominates the
reference. Hard limits: **at most 1 GB of input and output tensors, and at most 4 GB peak GPU
memory including the reference.** The GPU on this machine is shared with other work and has about
7 GB free.

## challenge.html

An HTML fragment rendered with MathJax (`\( \)` inline, `\[ \]` display). The browser parses the
HTML before MathJax sees it, so inside math write `\lt` / `\gt` (or `&lt;`), never a bare `<`
(`a<b` opens a `<b>` tag). Sections, in order:

1. A `<p>` (no heading) saying what to compute **and where it sits in the RL algorithm**: which
   algorithm, which step of its loop, why it matters. This is a teaching site; two or three
   sentences of context is the point, not filler.
2. `<h2>Implementation Requirements</h2>`: the `solve(...)` signature unchanged, what goes in
   which output, "Use only native features of the selected framework; external libraries are not
   permitted".
3. `<h2>Definition</h2>` (or a name that fits): the exact math, every convention spelled out
   (layout, done semantics, masks, tie-breaking, reductions, units).
4. `<h2>Example</h2>`: matches `generate_example_test()` exactly, with the expected outputs.
   Vectors in `<pre>`, matrices with `\begin{bmatrix}`.
5. `<h2>Constraints</h2>`: sizes, value ranges, dtypes, and the bullet
   `Performance is measured with <code>T</code> = 1,024, <code>N</code> = 16,384` (thousands
   separators, every parameter of the performance test).
6. `<h2>References</h2>`: the papers (arXiv links), and implementations worth reading.

## editorial.html

1. `<h2>Hints</h2>` with two to four `<details><summary>Hint n: ...</summary>...</details>`,
   from a nudge to the key idea. They are always visible; everything after them sits behind a
   "Show the full editorial" button.
2. `<h2>Why the reference is slow</h2>`: the actual bottleneck (launches, passes over memory,
   materialized intermediates, serialization, atomics...) and the **floor**: bytes moved or flops
   for the performance test, and what that costs at the GPU's bandwidth or throughput (RTX 4090:
   ~1,000 GB/s, ~80 TFLOP/s fp32 FMA).
3. `<h2>Approach</h2>` with numbered `<h3>` steps, from the simplest improvement to the best
   kernel, each saying which solution file implements it and why it is faster.
4. `<h2>Performance</h2>`: a table of the median times that `scripts/validate.py` measured for
   the reference and each solution ("measured on an RTX 4090"), with speedups, plus the floor.
5. `<h2>Pitfalls</h2>`: correctness traps of the algorithm (the bugs the targeted tests catch)
   and performance traps.

The UI shows the solution files under the editorial, so describe them rather than pasting code.

## Solutions

Each solution file is complete and runnable, starts like the generated starter (the same imports,
the same parameter comment above `solve`), and is commented where the technique is not obvious:
these files are teaching material. `solution.pytorch.py` shows the best pure-PyTorch approach
(vectorization, fusion, avoiding host syncs and launches, `torch.compile` where it helps).
`solution.triton.py` and `solution.cu` show a hand-written kernel. A JAX solution is welcome when
JAX has a natural idiom for the problem (`lax.associative_scan`, `vmap`, `segment_sum`).

All solutions must pass `scripts/validate.py --stress 5`, and the best should be **substantially**
faster than the reference (10&times; or more is typical; explain it in the editorial if not).

**Precision traps**: the runner disables TF32 for cuBLAS/cuDNN, so float32 `torch.matmul` is true
fp32. Triton's `tl.dot` uses TF32 by default and is then ~1e-3 accurate: pass
`input_precision="ieee"` when the tolerance needs it.

## Conventions

- **Rollouts are time-major**: `[T, N]` = steps &times; environments, as in CleanRL and SB3.
- **`dones[t] = 1` means the episode ended with step `t`**: do not bootstrap from the state after
  step `t`, and do not carry anything from step `t + 1` back into step `t`. Where the challenge
  separates terminations from truncations, say so explicitly.
- Actions and indices are `int32`, flags `uint8` (0/1), probabilities usually log-probabilities.
- Batches of independent problems lead with the batch dimension: `[B, ...]`.
- American spelling; `&le;`, `&ge;`, `&times;` in HTML text; numbers with thousands separators.
- Be original. Write every statement, test and solution yourself. Do not copy from other challenge
  sites; the LeetGPU challenge repository in particular is CC BY-NC-ND. Cite papers instead.

## Tags

Families: `Foundations`, `Dynamic Programming`, `Policy Gradient`, `Distributional`, `Replay`,
`Offline RL`, `LLM RL`, `MCTS`, `Model-Based`, `Environments`, `Multi-Agent`.
Algorithms: `REINFORCE`, `Actor-Critic`, `TRPO`, `PPO`, `IMPALA`, `Q-Learning`, `DQN`,
`Double DQN`, `DDPG`, `TD3`, `SAC`, `Behavior Cloning`, `AWR`, `AWAC`, `IQL`, `CQL`, `TD3+BC`.
Use one to three, the most specific algorithm first, then its family.

## Validating

```bash
.venv/bin/python scripts/validate.py challenges/medium/10_generalized_advantage_estimation --stress 5
.venv/bin/ruff format challenges && .venv/bin/ruff check challenges
```

`validate.py` checks the files and statement structure, runs every solution through the real
runner (Submit) and times it against the reference, checks that every generated starter compiles
but does not pass, and with `--stress K` reruns each solution on K extra seeds of the functional
tests and K fresh performance inputs.

To check that the tests reject a plausible wrong implementation (a "mutant"), or to try a solution
before saving it in `solution/`, run it through the real runner:

```bash
.venv/bin/python scripts/run_solution.py challenges/medium/10_generalized_advantage_estimation /tmp/mutant.py
# --mode functional (default: example + functional tests, no timing) | run | submit | stress
# --language pytorch|triton|cuda|jax (otherwise guessed from the file name)
```

**The GPU is shared, so it is locked** (`scripts/gpu_lock.py`). Timed and large-memory work holds
the lock exclusively, so nothing disturbs a measurement; small correctness checks share it. The
scripts above take the lock themselves. **Run every other GPU command through it too**, shared for
small correctness experiments (under ~500 MB) and exclusive for benchmarks and anything larger:

```bash
.venv/bin/python scripts/gpu_lock.py --shared -- .venv/bin/python check_something.py
.venv/bin/python scripts/gpu_lock.py -- .venv/bin/python benchmark.py
```

Never nest them (calling `validate.py` inside `gpu_lock.py` deadlocks), and never leave a GPU
process running in the background.

## Checklist

- [ ] `challenge.py`: name, tags, justified tolerances; reference asserts shapes and dtypes and is
      the plain definition (float64 where order matters); signature in `solve` order
- [ ] Functional tests: example, minimal sizes, parameter endpoints, zeros, negatives, block
      tails, a realistic size, targeted bug-catching cases with comments, one independently checked case
- [ ] Discrete outputs cannot flip on rounding (inputs with a margin, or a tolerant `check`)
- [ ] Performance test: &le; 1 GB of tensors, &le; 4 GB peak, reference &le; 2 s per run
- [ ] `challenge.html`: context paragraph, requirements, exact definition, example matching the
      example test, constraints with the performance bullet, references
- [ ] `editorial.html`: hints, bottleneck and floor, stepwise approach, measured table, pitfalls
- [ ] Solutions: PyTorch plus Triton and/or CUDA, commented, all pass `validate.py --stress 5`
- [ ] `ruff format` and `ruff check` are clean
