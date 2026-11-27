"""Generates each language's starter code from a challenge's `solve` signature.

A challenge can override any of them with a file in its `starter/` folder (see LANGUAGES).
"""

from .challenge_base import SCALAR_TYPES, TENSOR_TYPES

# language -> (starter override file, file name the solution is saved and run as)
LANGUAGES = {
    "pytorch": ("starter.pytorch.py", "solution.py"),
    "triton": ("starter.triton.py", "solution.py"),
    "cuda": ("starter.cu", "solution.cu"),
    "jax": ("starter.jax.py", "solution.py"),
}

TORCH_SCALARS = {"int": "int", "int64": "int", "float": "float"}


def _tensor_names(signature, directions=("in", "out", "inout")):
    return [n for n, (t, d) in signature.items() if t in TENSOR_TYPES and d in directions]


def _comment(names, what):
    return f"{', '.join(names)} {'is' if len(names) == 1 else 'are'} {what}"


def _python_params(signature, skip_out=False):
    params = []
    for name, (t, d) in signature.items():
        if skip_out and d == "out":
            continue
        params.append(f"{name}: {'torch.Tensor' if t in TENSOR_TYPES else TORCH_SCALARS[t]}")
    return params


def _python_def(params, suffix=":"):
    one_line = f"def solve({', '.join(params)}){suffix}"
    if len(one_line) <= 100:
        return one_line
    return "def solve(\n" + "".join(f"    {p},\n" for p in params) + f"){suffix}"


def pytorch(signature):
    names = _tensor_names(signature)
    return (
        "import torch\n\n\n"
        f"# {_comment(names, 'tensors on the GPU')}\n"
        f"{_python_def(_python_params(signature))}\n"
        "    pass\n"
    )


def triton(signature):
    names = _tensor_names(signature)
    return (
        "import torch\nimport triton\nimport triton.language as tl\n\n\n"
        f"# {_comment(names, 'tensors on the GPU')}\n"
        f"{_python_def(_python_params(signature))}\n"
        "    pass\n"
    )


def cuda(signature):
    headers = ["cuda_runtime.h"]
    params = []
    for name, (t, d) in signature.items():
        if t in TENSOR_TYPES:
            _, ctype, header = TENSOR_TYPES[t]
            if header and header not in headers:
                headers.append(header)
            params.append(f"{'const ' if d == 'in' else ''}{ctype}* {name}")
        else:
            params.append(f"{SCALAR_TYPES[t][1]} {name}")
    head = 'extern "C" void solve('
    one_line = head + ", ".join(params) + ") {}"
    if len(one_line) > 100:
        lines, line = [], head
        for i, p in enumerate(params):
            piece = p + (", " if i < len(params) - 1 else ") {}")
            if len(line) + len(piece.rstrip()) > 100 and line.strip():
                lines.append(line.rstrip())
                line = " " * 22
            line += piece
        lines.append(line)
        one_line = "\n".join(lines)
    return (
        "".join(f"#include <{h}>\n" for h in headers)
        + f"\n// {_comment(_tensor_names(signature), 'device pointers')}\n"
        + one_line
        + "\n"
    )


def jax(signature):
    static = [n for n, (t, d) in signature.items() if t in ("int", "int64")]
    outs = _tensor_names(signature, ("out", "inout"))
    ins = _tensor_names(signature, ("in", "inout"))
    params = [
        f"{n}: {'jax.Array' if t in TENSOR_TYPES else TORCH_SCALARS[t]}"
        for n, (t, d) in signature.items()
        if d != "out"
    ]
    returns = "jax.Array" if len(outs) == 1 else "tuple"
    names = ", ".join(f'"{n}"' for n in static) + ("," if len(static) == 1 else "")
    decorator = f"@partial(jax.jit, static_argnames=({names}))" if static else "@jax.jit"
    return (
        ("from functools import partial\n\n" if static else "")
        + "import jax\nimport jax.numpy as jnp\n\n\n"
        + f"# {_comment(ins, 'arrays on the GPU')}; return {', '.join(outs)}\n"
        + f"{decorator}\n"
        + f"{_python_def(params, f' -> {returns}:')}\n"
        + "    pass\n"
    )


GENERATORS = {"pytorch": pytorch, "triton": triton, "cuda": cuda, "jax": jax}


def starters(signature, folder=None):
    """{language: starter code}, using the challenge's own `starter/` files where present."""
    result = {}
    for lang, (override, _) in LANGUAGES.items():
        path = folder / "starter" / override if folder else None
        result[lang] = path.read_text() if path and path.exists() else GENERATORS[lang](signature)
    return result
