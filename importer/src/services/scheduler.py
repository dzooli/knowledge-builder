import threading
import time
import uuid
from typing import Optional

from loguru import logger

from ..config import Config
from .run_guard import ProcessingLock, ProcessingStatusTracker


class SchedulerCoordinator:
    """Coordinates scheduled execution with locking, cooldown, and backoff."""

    def __init__(
        self,
        processor,
        lock: Optional[ProcessingLock] = None,
        status_tracker: Optional[ProcessingStatusTracker] = None,
    ):
        self.document_processor = processor
        self.run_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.process_lock = lock or ProcessingLock()
        self.status_tracker = status_tracker or ProcessingStatusTracker()
        self._next_eligible_run_at: Optional[float] = None
        self._consecutive_failures: int = 0

        if hasattr(self.document_processor, "configure_run_controls"):
            self.document_processor.configure_run_controls(
                stop_event=self.stop_event,
                status_tracker=self.status_tracker,
                heartbeat_cb=self.process_lock.refresh_heartbeat,
            )

    @staticmethod
    def _base_cooldown_seconds() -> float:
        return max(float(Config.SCHEDULE_TIME), 1.0) * 60.0

    def _compute_backoff_seconds(self) -> float:
        base = self._base_cooldown_seconds()
        exponent = max(self._consecutive_failures - 1, 0)
        return min(base * (2**exponent), float(Config.FAILURE_BACKOFF_MAX_SECONDS))

    def _can_start_run(self, source: str) -> bool:
        if self.stop_event.is_set():
            logger.info(f"[scheduler] shutdown requested; skipping {source} run.")
            return False
        now = time.time()
        if self._next_eligible_run_at is not None and now < self._next_eligible_run_at:
            remaining = self._next_eligible_run_at - now
            logger.info(
                f"[scheduler] cooldown active ({remaining:.1f}s left); skipping {source} run."
            )
            return False
        return True

    def _run_with_guards(self, source: str) -> bool:
        run_id = f"{source}-{uuid.uuid4().hex[:8]}"
        if not self.process_lock.acquire(run_id):
            logger.warning(
                f"[scheduler] external processing lock active; skipping {source} run."
            )
            return False
        try:
            self.status_tracker.mark_running(run_id)
            self.document_processor.run_main_process()
            self._consecutive_failures = 0
            cooldown = self._base_cooldown_seconds()
            self._next_eligible_run_at = time.time() + cooldown
            self.status_tracker.mark_finished(self._next_eligible_run_at)
            logger.info(
                f"[scheduler] {source} run completed; next eligible in {cooldown:.0f}s."
            )
            return True
        except Exception as exc:
            self._consecutive_failures += 1
            backoff = self._compute_backoff_seconds()
            self._next_eligible_run_at = time.time() + backoff
            self.status_tracker.mark_failed(str(exc), self._next_eligible_run_at)
            logger.error(
                f"[scheduler] {source} run failed (streak={self._consecutive_failures}): "
                f"{exc}; backing off for {backoff:.0f}s."
            )
            return False
        finally:
            self.process_lock.release()

    def _execute_run(self, source: str) -> bool:
        if not self._can_start_run(source):
            return False
        if not self.run_lock.acquire(blocking=False):
            logger.warning(
                f"[scheduler] previous run still in progress; skipping {source} run."
            )
            return False
        try:
            if self.stop_event.is_set():
                return False
            return self._run_with_guards(source)
        finally:
            self.run_lock.release()

    def run_scheduled_job(self) -> bool:
        """Execute the main processing job if not locked or cooling down."""
        return self._execute_run("scheduled")

    def run_initial_process(self) -> bool:
        """Run initial processing if possible."""
        return self._execute_run("initial")

    def start_scheduler(self) -> None:
        """Start the fixed-delay scheduled execution loop."""
        if self._next_eligible_run_at is None:
            self._next_eligible_run_at = time.time() + self._base_cooldown_seconds()

        while not self.stop_event.is_set():
            if time.time() >= self._next_eligible_run_at:
                self.run_scheduled_job()
            self.stop_event.wait(timeout=1.0)

        self.status_tracker.mark_stopped()

    def request_stop(self) -> None:
        """Request a graceful shutdown."""
        self.stop_event.set()
