"""Finds the CUDA compiler, so that the site and scripts/validate.py compile with the same one."""

import glob
import os
import re
from pathlib import Path


def nvcc():
    """$NVCC, else the newest /usr/local/cuda*/bin/nvcc, else the nvcc on PATH."""
    if os.environ.get("NVCC"):
        return os.environ["NVCC"]
    found = glob.glob("/usr/local/cuda*/bin/nvcc")

    def version(path):  # cuda-12 is usually a symlink to cuda-12.x: compare the resolved paths
        return [int(n) for n in re.findall(r"\d+", str(Path(path).resolve()))]

    return max(found, key=version) if found else "nvcc"
