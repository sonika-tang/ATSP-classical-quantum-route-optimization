"""Files, hashes and environment records shared by QAOA benchmark v1 and v2.

Both benchmarks seal every record with a SHA-256 of its canonical JSON and write files
atomically, so they must hash and write in exactly the same way. These helpers were moved here
unchanged from the v1 runner (optimizer_simulator_benchmark), which re-exports them under the
same names; v2, the analysis, the deployment selection and the instance registry import them
from here. Any change to `canonical`, `_jsonable` or `seal` changes every record hash, so the
published runs would no longer verify: treat them as frozen.
"""

import contextlib
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from atsp.core import PROJECT_ROOT
from atsp.qaoa.primitives import library_versions


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def fingerprint(config: dict[str, Any]) -> str:
    return sha256_bytes(canonical(_jsonable(config)).encode())


def seal(record: dict) -> dict:
    """Add record_sha256 over the canonical JSON of everything else."""
    record = _jsonable({k: v for k, v in record.items() if k != "record_sha256"})
    record["record_sha256"] = sha256_bytes(canonical(record).encode())
    return record


def is_sealed(record: dict) -> bool:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return record.get("record_sha256") == sha256_bytes(canonical(body).encode())


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file in the same directory, fsync, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(
        path, json.dumps(_jsonable(obj), indent=2, ensure_ascii=False) + "\n"
    )


def write_new_json(path: Path, obj: Any) -> None:
    """Write a file that must not exist yet (frozen configuration files)."""
    if Path(path).exists():
        raise FileExistsError(f"Refusing to overwrite {path}.")
    atomic_write_json(path, obj)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _move_aside(path: Path, folder: str) -> Path:
    """Move a corrupt, failed or orphaned file into `folder` next to it (never delete it)."""
    target_dir = path.parent / folder
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = target_dir / f"{path.stem}.{stamp}{path.suffix}"
    shutil.move(str(path), target)
    return target


@contextlib.contextmanager
def exclusive_lock(lock: Path):
    """Refuse a second runner on the same benchmark (runs must be sequential)."""
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = lock.read_text(encoding="utf-8").strip()
        if pid.isdigit() and _pid_alive(int(pid)):
            raise RuntimeError(
                f"Another benchmark process (PID {pid}) holds {lock}; runs must be sequential."
            ) from None
        lock.unlink()  # stale lock of a process that no longer exists
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:  # pragma: no cover - psutil is optional
        return True  # cannot tell: be safe


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            check=False,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = dict(library_versions())
    for package in ("pandas", "fastapi", "pydantic", "psutil"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def environment_info() -> dict[str, Any]:
    """The computer the timings were measured on."""
    info: dict[str, Any] = {
        "hostname_sha256": sha256_bytes(socket.gethostname().encode())[:16],
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "python_executable": sys.executable,
        "versions": dependency_versions(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_files": (_git("status", "--porcelain") or "").splitlines(),
        "execution": "sequential, one process, one run at a time",
    }
    try:
        import psutil

        info["physical_cpus"] = psutil.cpu_count(logical=False)
        info["total_memory_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
        freq = psutil.cpu_freq()
        info["cpu_max_mhz"] = None if freq is None else freq.max
    except ImportError:  # pragma: no cover
        pass
    return info
