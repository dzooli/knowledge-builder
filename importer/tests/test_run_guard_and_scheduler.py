import json
import threading
import time

from importer.src.config import Config
from importer.src.models import DocumentWork
from importer.src.processing.document_processor import DocumentProcessor
from importer.src.processing.state_manager import StateManager
from importer.src.services.run_guard import ProcessingLock, ProcessingStatusTracker
from importer.src.services.scheduler import SchedulerCoordinator


def test_processing_lock_acquire_blocks_and_releases(tmp_path):
    lock_file = tmp_path / "importer.lock"
    lock_a = ProcessingLock(lock_path=lock_file, stale_seconds=60)
    lock_b = ProcessingLock(lock_path=lock_file, stale_seconds=60)

    assert lock_a.acquire("run-1") is True
    assert lock_a.is_locked() is True
    assert lock_b.acquire("run-2") is False

    lock_a.refresh_heartbeat()
    meta = json.loads(lock_file.read_text(encoding="utf-8"))
    assert meta["run_id"] == "run-1"
    assert lock_b.acquire("run-2") is False

    lock_a.release()
    assert lock_file.exists() is False
    assert lock_b.acquire("run-2") is True
    lock_b.release()


def test_processing_lock_reclaims_stale_lock(tmp_path):
    lock_file = tmp_path / "importer.lock"
    lock_file.write_text(
        json.dumps({"run_id": "dead", "pid": 99999, "heartbeat_at": time.time() - 120}),
        encoding="utf-8",
    )

    lock = ProcessingLock(lock_path=lock_file, stale_seconds=30)
    assert lock.acquire("run-new") is True
    meta = json.loads(lock_file.read_text(encoding="utf-8"))
    assert meta["run_id"] == "run-new"
    lock.release()


def test_status_tracker_lifecycle(tmp_path):
    status_file = tmp_path / "status.json"
    tracker = ProcessingStatusTracker(status_path=status_file)

    tracker.mark_running("run-abc")
    tracker.update_progress(doc_id=7, chunk="1/3", docs_delta=1, chunks_delta=2)
    snap = tracker.read_status()
    assert snap["state"] == "running"
    assert snap["run_id"] == "run-abc"
    assert snap["current_doc_id"] == 7
    assert snap["current_chunk"] == "1/3"
    assert snap["docs_processed"] == 1
    assert snap["chunks_processed"] == 2

    tracker.mark_failed("boom", next_eligible_run_at=time.time() + 60)
    snap = tracker.read_status()
    assert snap["state"] == "error"
    assert snap["consecutive_failures"] == 1
    assert snap["last_error"] == "boom"

    tracker.mark_finished(next_eligible_run_at=time.time() + 300)
    snap = tracker.read_status()
    assert snap["state"] == "idle"
    assert snap["consecutive_failures"] == 0
    assert snap["last_error"] is None

    tracker.mark_stopped()
    assert tracker.read_status()["state"] == "stopped"


def test_scheduler_skips_when_external_lock_held(tmp_path):
    lock_file = tmp_path / "importer.lock"
    external_lock = ProcessingLock(lock_path=lock_file, stale_seconds=120)
    assert external_lock.acquire("other-proc") is True

    calls = {"count": 0}

    class DummyProcessor:
        def run_main_process(self):
            calls["count"] += 1

    scheduler = SchedulerCoordinator(
        DummyProcessor(),
        lock=ProcessingLock(lock_path=lock_file, stale_seconds=120),
        status_tracker=ProcessingStatusTracker(status_path=tmp_path / "status.json"),
    )
    assert scheduler.run_scheduled_job() is False
    assert calls["count"] == 0
    external_lock.release()


def test_scheduler_cooldown_and_exponential_backoff(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "SCHEDULE_TIME", 1)
    monkeypatch.setattr(Config, "FAILURE_BACKOFF_MAX_SECONDS", 300)

    state = {"should_fail": False, "runs": 0}

    class FlakyProcessor:
        def run_main_process(self):
            state["runs"] += 1
            if state["should_fail"]:
                raise RuntimeError("backend overloaded")

    scheduler = SchedulerCoordinator(
        FlakyProcessor(),
        lock=ProcessingLock(lock_path=tmp_path / "importer.lock", stale_seconds=120),
        status_tracker=ProcessingStatusTracker(status_path=tmp_path / "status.json"),
    )

    # Initial run succeeds and sets post-run cooldown (~60s)
    assert scheduler.run_initial_process() is True
    assert state["runs"] == 1
    # Immediate scheduled tick must be skipped due to post-run cooldown
    assert scheduler.run_scheduled_job() is False
    assert state["runs"] == 1

    # Force cooldown elapsed and test exponential backoff on consecutive failures
    state["should_fail"] = True
    scheduler._next_eligible_run_at = 0.0  # noqa: SLF001
    assert scheduler.run_scheduled_job() is False
    first_backoff = scheduler._next_eligible_run_at - time.time()  # noqa: SLF001
    assert 50 <= first_backoff <= 65

    scheduler._next_eligible_run_at = 0.0  # noqa: SLF001
    assert scheduler.run_scheduled_job() is False
    second_backoff = scheduler._next_eligible_run_at - time.time()  # noqa: SLF001
    assert 110 <= second_backoff <= 125

    # Recovery resets failure streak
    state["should_fail"] = False
    scheduler._next_eligible_run_at = 0.0  # noqa: SLF001
    assert scheduler.run_scheduled_job() is True
    assert scheduler._consecutive_failures == 0  # noqa: SLF001


def test_document_processor_respects_stop_event_and_max_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "CHUNK_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(Config, "MAX_DOCS_PER_RUN", 1)
    monkeypatch.setattr(Config, "FORCE_REPROCESS", True)

    processor = DocumentProcessor.__new__(DocumentProcessor)
    processor.state_manager = StateManager(state_path=tmp_path / "state.json")

    class DummyBootstrapper:
        @staticmethod
        def bootstrap_all_services():
            return None

    class DummyPaperless:
        @staticmethod
        def iter_documents():
            return iter([{"id": 1}, {"id": 2}])

    processed_chunks = []
    stop_event = threading.Event()
    heartbeats = {"count": 0}
    tracker = ProcessingStatusTracker(status_path=tmp_path / "status.json")

    class DummyOrchestrator:
        @staticmethod
        def process_chunk(source_id, chunk_id, source_url, chunk_text):
            processed_chunks.append((source_id, chunk_id))
            if source_id == "1" and chunk_id == "c1":
                stop_event.set()

    processor.bootstrapper = DummyBootstrapper()  # type: ignore[assignment]
    processor.paperless_connector = DummyPaperless()  # type: ignore[assignment]
    processor.agent_orchestrator = DummyOrchestrator()  # type: ignore[assignment]
    processor.configure_run_controls(
        stop_event=stop_event,
        status_tracker=tracker,
        heartbeat_cb=lambda: heartbeats.__setitem__("count", heartbeats["count"] + 1),
    )

    # First check: mid-document stop prevents finalize_document
    work = DocumentWork(doc_id=1, source_url="", chunks=["a", "b"], text_hash="h1", doc={})
    assert processor.run_downstream_steps(work) is False
    assert processed_chunks == [("1", "c1")]
    assert heartbeats["count"] >= 2

    # Second check: MAX_DOCS_PER_RUN=1 stops after 1 document even when stop_event is clear
    stop_event.clear()
    processed_docs = []
    monkeypatch.setattr(
        processor,
        "process_document",
        lambda doc: processed_docs.append(doc["id"]) or True,
    )
    processor.run_main_process()
    assert processed_docs == [1]
