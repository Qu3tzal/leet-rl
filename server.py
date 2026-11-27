"""LeetRL: serves the UI and runs solutions on this machine's GPU.

    .venv/bin/python server.py [port]        (default port 8091)

Solutions are arbitrary code executed as you, so the server only listens on
127.0.0.1 and rejects requests that do not originate from its own pages.
"""

import glob
import hashlib
import html
import importlib.util
import json
import mimetypes
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from core.starters import LANGUAGES, starters  # noqa: E402

CHALLENGES_DIR = ROOT / "challenges"
STATIC_DIR = ROOT / "static"
DB_PATH = ROOT / "data" / "leetrl.db"
TRACES_DIR = ROOT / "data" / "traces"  # <submission id>.json, Chrome trace format
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
TIMEOUT_S = 300  # generous: JAX and torch.compile recompile for every new input shape
MAX_OUTPUT_BYTES = 256 * 1024
DIFFICULTIES = ["easy", "medium", "hard"]
# Editorial solution files, in the order they are shown.
SOLUTION_FILES = {
    "pytorch": "solution.pytorch.py",
    "triton": "solution.triton.py",
    "cuda": "solution.cu",
    "jax": "solution.jax.py",
}

NVCC = os.environ.get("NVCC") or (sorted(glob.glob("/usr/local/cuda*/bin/nvcc")) or ["nvcc"])[-1]


def command_output(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout
    except OSError:
        return ""


def load_info():
    gpu = command_output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0")
    nvcc_release = re.search(r"release ([\d.]+)", command_output(NVCC, "--version"))
    return {
        "gpu": gpu.strip() or "Unknown GPU",
        "versions": {
            "pytorch": f"PyTorch {version('torch')}",
            "triton": f"Triton {version('triton')}",
            "cuda": f"CUDA {nvcc_release.group(1)}" if nvcc_release else "nvcc not found",
            "jax": f"JAX {version('jax')}",
        },
    }


def load_challenge(path):
    spec = importlib.util.spec_from_file_location(f"challenge_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Challenge(device="cpu")  # only its metadata is used here


def load_challenges():
    challenges = {}
    for path in sorted(CHALLENGES_DIR.glob("*/*/challenge.py")):
        folder = path.parent
        try:
            ch = load_challenge(path)
            signature = ch.get_solve_signature()
        except Exception:
            print(f"Skipping {folder.relative_to(ROOT)}: it fails to load", file=sys.stderr)
            traceback.print_exc()
            continue
        description = (folder / "challenge.html").read_text()
        first_paragraph = re.search(r"<p>(.*?)</p>", description, re.S)
        summary = re.sub(r"<[^>]+>", "", first_paragraph.group(1)) if first_paragraph else ""
        slug = re.sub(r"[^a-z0-9]+", "-", ch.name.lower()).strip("-")
        editorial = folder / "editorial.html"
        solutions = {
            lang: (folder / "solution" / file).read_text()
            for lang, file in SOLUTION_FILES.items()
            if (folder / "solution" / file).exists()
        }
        challenges[slug] = {
            "id": int(folder.name.split("_")[0]),
            "slug": slug,
            "name": ch.name,
            "difficulty": folder.parent.name,
            "tags": list(ch.tags),
            "summary": " ".join(html.unescape(summary).split()),
            "languages": list(LANGUAGES),
            "html": description,
            "editorial": editorial.read_text() if editorial.exists() else "",
            "solutions": solutions,
            "starters": starters(signature, folder),
            "dir": str(folder),
            # The reference baseline is re-timed whenever the challenge changes.
            "version": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        }
    order = lambda c: (DIFFICULTIES.index(c["difficulty"]), c["id"])  # noqa: E731
    return {c["slug"]: c for c in sorted(challenges.values(), key=order)}


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id INTEGER PRIMARY KEY, slug TEXT, language TEXT, status TEXT, runtime_ms REAL,
                baseline_ms REAL, passed INTEGER, total INTEGER, code TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS solved (
                slug TEXT, language TEXT, PRIMARY KEY (slug, language));
            CREATE TABLE IF NOT EXISTS baselines (
                slug TEXT, version TEXT, gpu TEXT, runtime_ms REAL,
                PRIMARY KEY (slug, version, gpu));
            """
        )


def solved_by_slug():
    result = {}
    with db() as conn:
        for row in conn.execute("SELECT slug, language FROM solved"):
            result.setdefault(row["slug"], []).append(row["language"])
    return result


def cached_baseline(challenge):
    with db() as conn:
        row = conn.execute(
            "SELECT runtime_ms FROM baselines WHERE slug = ? AND version = ? AND gpu = ?",
            (challenge["slug"], challenge["version"], INFO["gpu"]),
        ).fetchone()
    return row["runtime_ms"] if row else None


INFO = load_info()
CHALLENGES = load_challenges()
PUBLIC_FIELDS = ("id", "slug", "name", "difficulty", "tags", "summary", "languages")

job_lock = threading.Lock()  # one solution on the GPU at a time, so timings are not disturbed
job = {"proc": None, "killed_by": None}


def kill_job(reason):
    proc = job["proc"]
    if proc and proc.poll() is None:
        job["killed_by"] = reason
        os.killpg(proc.pid, signal.SIGKILL)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, file):
        body = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def is_local_request(self):
        allowed = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in allowed and (
            origin is None or urlparse(origin).netloc in allowed
        )

    def do_GET(self):
        if not self.is_local_request():
            return self.send_error(403)
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]

        if parts[:1] == ["api"]:
            if parts == ["api", "info"]:
                return self.send_json(INFO)
            if parts == ["api", "challenges"]:
                solved = solved_by_slug()
                return self.send_json(
                    [
                        {**{k: c[k] for k in PUBLIC_FIELDS}, "solved": solved.get(c["slug"], [])}
                        for c in CHALLENGES.values()
                    ]
                )
            if len(parts) == 3 and parts[1] == "challenges" and parts[2] in CHALLENGES:
                c = CHALLENGES[parts[2]]
                data = {k: v for k, v in c.items() if k not in ("dir", "version")}
                return self.send_json(
                    {
                        **data,
                        "solved": solved_by_slug().get(c["slug"], []),
                        "baseline_ms": cached_baseline(c),
                    }
                )
            if parts == ["api", "submissions"]:
                slug = parse_qs(url.query).get("slug", [""])[0]
                with db() as conn:
                    rows = conn.execute(
                        "SELECT id, language, status, runtime_ms, baseline_ms, passed, total, "
                        "created_at FROM submissions WHERE slug = ? ORDER BY id DESC",
                        (slug,),
                    ).fetchall()
                return self.send_json(
                    [{**dict(r), "trace": (TRACES_DIR / f"{r['id']}.json").exists()} for r in rows]
                )
            if len(parts) == 4 and parts[1] == "submissions" and parts[3] == "trace":
                file = TRACES_DIR / f"{parts[2]}.json"
                if not parts[2].isdigit() or not file.exists():
                    return self.send_error(404)
                return self.send_file(file)
            if len(parts) == 3 and parts[1] == "submissions" and parts[2].isdigit():
                with db() as conn:
                    row = conn.execute(
                        "SELECT * FROM submissions WHERE id = ?", (int(parts[2]),)
                    ).fetchone()
                return self.send_json(dict(row)) if row else self.send_error(404)
            return self.send_error(404)

        if parts[:1] == ["static"]:
            file = (STATIC_DIR / "/".join(parts[1:])).resolve()
            if not file.is_file() or STATIC_DIR not in file.parents:
                return self.send_error(404)
        else:
            file = STATIC_DIR / "index.html"  # the single-page app handles its own routes
        self.send_file(file)

    def do_POST(self):
        # Requiring a JSON content type forces a CORS preflight for cross-site pages, which we
        # never answer: other websites cannot make this server run code.
        if not self.is_local_request() or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        if self.path == "/api/cancel":
            kill_job("cancel")
            return self.send_json({})
        if self.path != "/api/run":
            return self.send_error(404)

        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        challenge = CHALLENGES.get(body.get("slug"))
        lang, mode, code = body.get("language"), body.get("mode"), body.get("code")
        if (
            not challenge
            or lang not in challenge["languages"]
            or mode not in ("run", "submit")
            or not isinstance(code, str)
        ):
            return self.send_error(400)
        if not job_lock.acquire(blocking=False):
            return self.send_json({"error": "Another run is already in progress."}, 409)
        try:
            self.run_solution(challenge, lang, mode, code)
        finally:
            job["proc"] = None
            job_lock.release()

    def run_solution(self, challenge, lang, mode, code):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(event):
            try:
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()
            except OSError:  # browser went away
                kill_job("cancel")

        baseline_ms = cached_baseline(challenge)
        result = None
        output_bytes = 0
        with tempfile.TemporaryDirectory(prefix="leetrl-") as tmp:
            solution = Path(tmp) / LANGUAGES[lang][1]
            solution.write_text(code)
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "runner.py"),
                challenge["dir"],
                lang,
                mode,
                str(solution),
            ]
            if mode == "submit" and baseline_ms is None:
                cmd.append("--baseline")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                cwd=tmp,
                env={**os.environ, "NVCC": NVCC},
                start_new_session=True,  # own process group, so kill_job also reaps nvcc
            )
            job.update(proc=proc, killed_by=None)
            timer = threading.Timer(TIMEOUT_S, kill_job, ["timeout"])
            timer.start()
            # Runner events are lines starting with \x1e; anything else is the solution's output.
            for line in proc.stdout:
                text, is_event, payload = line.rstrip("\n").partition("\x1e")
                if text or not is_event:
                    output_bytes += len(text) + 1
                    if output_bytes <= MAX_OUTPUT_BYTES:
                        send({"type": "out", "text": text})
                    elif output_bytes - len(text) - 1 <= MAX_OUTPUT_BYTES:
                        send({"type": "log", "text": "[output truncated]", "cls": "warn"})
                if is_event:
                    event = json.loads(payload)
                    if event["type"] == "result":
                        result = event
                    else:
                        send(event)
            proc.wait()
            timer.cancel()
            # The runner leaves its trace in the temporary directory, which is about to vanish.
            trace = result and result.pop("trace", None)
            trace = Path(trace).read_bytes() if trace else None

        if result is None:
            if job["killed_by"] == "timeout":
                result = {"status": "Time Limit Exceeded"}
                send({"type": "log", "text": f"Killed after {TIMEOUT_S}s.", "cls": "err"})
            elif job["killed_by"] == "cancel":
                result = {"status": "Cancelled"}
            else:
                result = {"status": "Runtime Error"}
                reason = (
                    f"signal {signal.Signals(-proc.returncode).name}"
                    if proc.returncode < 0
                    else f"exit code {proc.returncode}"
                )
                send({"type": "log", "text": f"Process terminated ({reason}).", "cls": "err"})
            result["type"] = "result"

        if result.get("baseline_ms") is not None:
            with db() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO baselines VALUES (?, ?, ?, ?)",
                    (challenge["slug"], challenge["version"], INFO["gpu"], result["baseline_ms"]),
                )
        elif result.get("runtime_ms") is not None:
            result["baseline_ms"] = baseline_ms

        if mode == "submit" and result["status"] != "Cancelled":
            with db() as conn:
                result["submission_id"] = conn.execute(
                    "INSERT INTO submissions (slug, language, status, runtime_ms, baseline_ms, "
                    "passed, total, code, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        challenge["slug"],
                        lang,
                        result["status"],
                        result.get("runtime_ms"),
                        result.get("baseline_ms"),
                        result.get("passed"),
                        result.get("total"),
                        code,
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                ).lastrowid
                if trace:
                    (TRACES_DIR / f"{result['submission_id']}.json").write_bytes(trace)
                    result["trace"] = True
                if result["status"] == "Accepted":
                    conn.execute(
                        "INSERT OR IGNORE INTO solved VALUES (?, ?)", (challenge["slug"], lang)
                    )
        send(result)


if __name__ == "__main__":
    init_db()
    print(f"LeetRL: http://localhost:{PORT}  ({len(CHALLENGES)} challenges, {INFO['gpu']})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
