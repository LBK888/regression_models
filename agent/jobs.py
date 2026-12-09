"""Background jobs for long runs (Benchmark Run, Auto Digging, edge deployment).

A job is a separate ``cli.py`` process with its own folder under
``runs/_agent_jobs/<job_id>/``:

    status.json   state (starting | running | done | failed | cancelled), progress, timestamps, pid
    log.txt       the run log, one line per message
    result.json   the command's JSON result once it finished
    cancel        created by ``cancel_job``; the process stops at its next safe point

Separate processes keep the MCP server responsive, survive a client
reconnect, and let several runs proceed side by side.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import DEFAULT_OUTPUT_ROOT  # noqa: E402

JOBS_ROOT = Path(DEFAULT_OUTPUT_ROOT) / "_agent_jobs"
FINAL_STATES = {"done", "failed", "cancelled"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    for _attempt in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError:
            time.sleep(0.05)
    return {}


class JobReporter:
    """Used inside the job process: status, log and cancellation."""

    def __init__(self, job_dir: str | Path) -> None:
        self.folder = Path(job_dir)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.status_path = self.folder / "status.json"
        self.status = _read_json(self.status_path) or {"job_id": self.folder.name, "created": _now()}
        self.status.update(state="running", pid=os.getpid(), started=_now(), updated=_now())
        self._last_write = 0.0
        self._flush(force=True)

    def _flush(self, *, force: bool = False) -> None:
        if not force and time.time() - self._last_write < 0.5:
            return
        self.status["updated"] = _now()
        _write_json(self.status_path, self.status)
        self._last_write = time.time()

    def log(self, message: str) -> None:
        with (self.folder / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"{datetime.now().strftime('%H:%M:%S')} {message}\n")
        self.status["last_message"] = str(message)[:300]
        self._flush()

    def progress(self, current: int, total: int, label: str) -> None:
        self.status["progress"] = {
            "current": int(current),
            "total": int(max(total, 1)),
            "percent": round(100.0 * int(current) / max(int(total), 1), 1),
            "label": str(label),
        }
        self._flush()

    def should_stop(self) -> bool:
        return (self.folder / "cancel").exists()

    def finish(self, state: str, *, result: Any = None, error: str | None = None) -> None:
        if result is not None:
            _write_json(self.folder / "result.json", result)
        self.status.update(state=state, finished=_now())
        if error:
            self.status["error"] = error
        self._flush(force=True)


def _cli_command() -> list[str]:
    return [sys.executable, str(PROJECT_ROOT / "cli.py")]


def start_job(kind: str, arguments: Sequence[str]) -> dict[str, Any]:
    """Start ``cli.py <arguments> --job-dir <folder>`` detached; return its status."""

    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    job_id = f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
    folder = JOBS_ROOT / job_id
    folder.mkdir()
    # global options go before the subcommand
    command = [*_cli_command(), "--quiet", "--job-dir", str(folder), *arguments]
    _write_json(folder / "status.json", {
        "job_id": job_id,
        "kind": kind,
        "state": "starting",
        "created": _now(),
        "command": command,
    })
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    with (folder / "stdout.txt").open("wb") as stdout, (folder / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(
            command, cwd=str(PROJECT_ROOT), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            creationflags=flags, env=environment, close_fds=True,
        )
    status = _read_json(folder / "status.json")
    status["pid"] = process.pid
    if status.get("state") == "starting":
        _write_json(folder / "status.json", status)
    return job_status(job_id)


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _folder(job_id: str) -> Path:
    folder = JOBS_ROOT / Path(str(job_id)).name
    if not folder.is_dir():
        raise ValueError(f"Unknown job {job_id!r}; list jobs to see the ids")
    return folder


def job_status(job_id: str, *, log_lines: int = 15) -> dict[str, Any]:
    folder = _folder(job_id)
    status = _read_json(folder / "status.json")
    state = status.get("state")
    if state not in FINAL_STATES and not _pid_alive(status.get("pid")):
        # without a pid yet, give the starting process a moment before calling it dead
        created = status.get("created") or _now()
        age = (datetime.now() - datetime.fromisoformat(created)).total_seconds()
        if status.get("pid") or age > 20:
            stderr = (folder / "stderr.txt").read_text(encoding="utf-8", errors="replace")[-2000:] \
                if (folder / "stderr.txt").exists() else ""
            status.update(state="failed", error="the job process ended without reporting a result",
                          stderr_tail=stderr)
            _write_json(folder / "status.json", status)
    log_path = folder / "log.txt"
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        status["log_tail"] = lines[-log_lines:]
    status["has_result"] = (folder / "result.json").exists()
    status["cancel_requested"] = (folder / "cancel").exists()
    status.pop("command", None)
    return status


def job_result(job_id: str) -> dict[str, Any]:
    folder = _folder(job_id)
    status = job_status(job_id, log_lines=40)
    if status.get("state") not in FINAL_STATES:
        return {"job_id": job_id, "state": status.get("state"), "progress": status.get("progress"),
                "note": "still running; poll the status again later"}
    payload = _read_json(folder / "result.json")
    return {"job_id": job_id, "state": status.get("state"), "error": status.get("error"), "result": payload or None,
            "log_tail": status.get("log_tail")}


def cancel_job(job_id: str) -> dict[str, Any]:
    folder = _folder(job_id)
    (folder / "cancel").write_text(_now(), encoding="utf-8")
    return job_status(job_id)


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    if not JOBS_ROOT.is_dir():
        return []
    folders = sorted((path for path in JOBS_ROOT.iterdir() if path.is_dir()),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    rows = []
    for folder in folders[:limit]:
        status = job_status(folder.name, log_lines=0)
        rows.append({key: status.get(key) for key in ("job_id", "kind", "state", "created", "finished", "progress",
                                                       "last_message", "error")})
    return rows
