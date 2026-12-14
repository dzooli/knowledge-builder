"""Cross-process run locking and live status tracking for anti-overload protection."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger

from ..config import Config


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via a temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


class ProcessingLock:
    """Cross-process exclusive lock file with heartbeat and stale-lock recovery."""

    def __init__(
        self,
        lock_path: Optional[Path] = None,
        stale_seconds: Optional[int] = None,
    ):
        self.lock_path: Path = lock_path or Config.LOCK_PATH
        self.stale_seconds: int = (
            Config.LOCK_STALE_SECONDS if stale_seconds is None else stale_seconds
        )
        self._held: bool = False
        self._run_id: Optional[str] = None
        self._started_at: float = 0.0

    def _build_metadata(self, run_id: str, now: float) -> Dict[str, Any]:
        return {
            "run_id": run_id,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": self._started_at or now,
            "started_at_iso": _utc_iso(self._started_at or now),
            "heartbeat_at": now,
            "heartbeat_at_iso": _utc_iso(now),
        }

    def _create_exclusive(self, metadata: Dict[str, Any]) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(
                str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
            )
        except FileExistsError:
            return False
        try:
            os.write(fd, json.dumps(metadata, indent=2).encode("utf-8"))
        finally:
            os.close(fd)
        return True

    def _read_lock_info(self) -> Dict[str, Any]:
        with contextlib.suppress(Exception):
            raw = self.lock_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        return {}

    def _lock_age_seconds(self, info: Dict[str, Any]) -> Optional[float]:
        hb = info.get("heartbeat_at")
        if isinstance(hb, (int, float)):
            return max(0.0, time.time() - float(hb))
        with contextlib.suppress(OSError):
            return max(0.0, time.time() - self.lock_path.stat().st_mtime)
        return None

    def _reclaim_if_stale(self) -> bool:
        info = self._read_lock_info()
        age = self._lock_age_seconds(info)
        if age is None:
            return True
        if age < self.stale_seconds:
            logger.warning(
                f"[lock] active lock held by pid={info.get('pid')} "
                f"host={info.get('hostname')} run_id={info.get('run_id')} age={age:.1f}s"
            )
            return False
        logger.warning(
            f"[lock] reclaiming stale lock pid={info.get('pid')} "
            f"run_id={info.get('run_id')} age={age:.1f}s >= {self.stale_seconds}s"
        )
        with contextlib.suppress(FileNotFoundError):
            self.lock_path.unlink()
        return True

    def acquire(self, run_id: str) -> bool:
        """Acquire the cross-process lock, reclaiming stale locks if expired."""
        now = time.time()
        self._started_at = now
        metadata = self._build_metadata(run_id, now)

        if self._create_exclusive(metadata):
            self._held = True
            self._run_id = run_id
            return True

        if not self._reclaim_if_stale():
            return False

        if self._create_exclusive(metadata):
            self._held = True
            self._run_id = run_id
            return True
        return False

    def refresh_heartbeat(self) -> None:
        """Refresh the lock heartbeat timestamp so active slow runs stay valid."""
        if not self._held or not self._run_id:
            return
        metadata = self._build_metadata(self._run_id, time.time())
        with contextlib.suppress(OSError):
            _atomic_write_json(self.lock_path, metadata)

    def is_locked(self) -> bool:
        """Return True if a non-stale lock file currently exists."""
        if not self.lock_path.exists():
            return False
        age = self._lock_age_seconds(self._read_lock_info())
        return age is not None and age < self.stale_seconds

    def release(self) -> None:
        """Release the lock file if held by this instance."""
        if not self._held:
            return
        info = self._read_lock_info()
        owner_id = info.get("run_id")
        if owner_id is None or owner_id == self._run_id:
            with contextlib.suppress(FileNotFoundError):
                self.lock_path.unlink()
        self._held = False
        self._run_id = None
        self._started_at = 0.0


class ProcessingStatusTracker:
    """Persists live importer processing status atomically to a JSON file."""

    def __init__(self, status_path: Optional[Path] = None):
        self.status_path: Path = status_path or Config.STATUS_PATH
        self._status: Dict[str, Any] = {
            "state": "idle",
            "run_id": None,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": None,
            "updated_at": None,
            "finished_at": None,
            "next_eligible_run_at": None,
            "current_doc_id": None,
            "current_chunk": None,
            "docs_processed": 0,
            "chunks_processed": 0,
            "consecutive_failures": 0,
            "last_error": None,
        }

    def _flush(self) -> None:
        self._status["updated_at"] = _utc_iso(time.time())
        with contextlib.suppress(OSError):
            _atomic_write_json(self.status_path, self._status)

    def mark_running(self, run_id: str) -> None:
        """Record the start of a processing run."""
        now_iso = _utc_iso(time.time())
        self._status.update(
            {
                "state": "running",
                "run_id": run_id,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "started_at": now_iso,
                "finished_at": None,
                "current_doc_id": None,
                "current_chunk": None,
                "docs_processed": 0,
                "chunks_processed": 0,
                "last_error": None,
            }
        )
        self._flush()

    def update_progress(
        self,
        doc_id: Optional[int] = None,
        chunk: Optional[str] = None,
        docs_delta: int = 0,
        chunks_delta: int = 0,
    ) -> None:
        """Update active document/chunk progress and counters."""
        if doc_id is not None:
            self._status["current_doc_id"] = doc_id
        if chunk is not None:
            self._status["current_chunk"] = chunk
        if docs_delta:
            self._status["docs_processed"] = int(self._status["docs_processed"]) + docs_delta
        if chunks_delta:
            self._status["chunks_processed"] = int(self._status["chunks_processed"]) + chunks_delta
        self._flush()

    def mark_finished(self, next_eligible_run_at: Optional[float] = None) -> None:
        """Record successful completion of a run and reset failure streak."""
        self._status.update(
            {
                "state": "idle",
                "finished_at": _utc_iso(time.time()),
                "next_eligible_run_at": _utc_iso(next_eligible_run_at)
                if next_eligible_run_at
                else None,
                "current_doc_id": None,
                "current_chunk": None,
                "consecutive_failures": 0,
                "last_error": None,
            }
        )
        self._flush()

    def mark_failed(
        self, error_msg: str, next_eligible_run_at: Optional[float] = None
    ) -> None:
        """Record a failed run with error details and backoff timestamp."""
        self._status.update(
            {
                "state": "error",
                "finished_at": _utc_iso(time.time()),
                "next_eligible_run_at": _utc_iso(next_eligible_run_at)
                if next_eligible_run_at
                else None,
                "current_doc_id": None,
                "current_chunk": None,
                "consecutive_failures": int(self._status["consecutive_failures"]) + 1,
                "last_error": error_msg,
            }
        )
        self._flush()

    def mark_stopped(self) -> None:
        """Record graceful scheduler shutdown."""
        self._status.update(
            {
                "state": "stopped",
                "finished_at": _utc_iso(time.time()),
                "current_doc_id": None,
                "current_chunk": None,
            }
        )
        self._flush()

    def read_status(self) -> Dict[str, Any]:
        """Read persisted status from disk, falling back to in-memory snapshot."""
        if self.status_path.exists():
            with contextlib.suppress(Exception):
                data = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        return dict(self._status)


__all__ = ["ProcessingLock", "ProcessingStatusTracker"]
