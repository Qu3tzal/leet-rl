# LeetRL

A local, LeetCode-style site for learning to implement the popular reinforcement learning
algorithms *fast*. Every challenge is one hot path of a real algorithm (GAE for PPO, the C51
projection, V-trace, PUCT selection, the GRPO loss, a vectorized environment step, ...): you write
`solve` in **PyTorch, Triton, CUDA or JAX**, it is checked against a reference implementation and
timed on this machine's GPU, and you see how many times faster it is than the reference. Each
challenge has an editorial with progressive hints, the optimized approach and working solutions in
several languages.

Modelled on [LeetGPU Local](https://github.com/Qu3tzal/open-leetgpu-interface), with challenges
written for this project.

## Run

```bash
.venv/bin/python server.py
```

Then open <http://localhost:8091>. An optional argument changes the port.

## Setup (already done on this machine)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch "jax[cuda12]" numpy ruff
```

CUDA solutions are compiled with the newest `nvcc` under `/usr/local/cuda*/bin` (override with the
`NVCC` environment variable). Triton comes with PyTorch.

## How it works

- `server.py`: standard-library HTTP server. It serves `static/`, lists the challenges in
  `challenges/`, stores submissions in `data/leetrl.db`, and spawns one `runner.py` process per
  Run/Submit.
- `runner.py`: loads the challenge, calls your `solve`, and compares its outputs with the
  challenge's `reference_impl`. Outputs you are meant to write start out as NaN or garbage, so
  forgotten elements fail.
  - **Run**: the example test only, printing input, output and expected output.
  - **Submit**: all functional tests, then the performance test: 2 warmup runs and 15 timed runs
    on fresh inputs. The runtime is the median (`solve` plus a device sync). The first accepted
    submission of a challenge also times the reference implementation the same way (cached per
    GPU and challenge version), and every accepted submission shows its speedup over it. Accepted
    submissions also get a `torch.profiler` trace, which **Trace** in the Submissions tab opens in
    [Perfetto](https://ui.perfetto.dev).
- The **Editorial** tab shows the hints right away; the full write-up and the solutions are behind a
  button, so you can try first. **Load into editor** puts a solution in the editor.
- Code drafts are kept in the browser (`localStorage`), per challenge and language.
- TF32 is disabled (`NVIDIA_TF32_OVERRIDE=0`), so float32 matmuls are true float32, matching the
  tolerances.

Solutions run as ordinary processes under your user account, without a sandbox. The server
listens on 127.0.0.1 only and refuses requests from other origins.

## Writing challenges

See [AUTHORING.md](AUTHORING.md). In short: a challenge is a folder with `challenge.py` (signature,
reference, tests), `challenge.html` (statement), `editorial.html` and `solution/`. Starter code is
generated from the signature. Check a challenge with

```bash
.venv/bin/python scripts/validate.py challenges/medium/10_generalized_advantage_estimation --stress 5
```

which runs every editorial solution through the real runner, makes sure the starters compile but
do not pass, and re-runs the tests on other seeds to catch flaky tolerances. `scripts/run_solution.py`
runs a single file (useful to confirm that a buggy solution is rejected), and `scripts/gpu_lock.py`
keeps parallel GPU work from disturbing timings.
