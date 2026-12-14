# Scheduler & Run Coordination

The scheduler ensures periodic, non-overlapping ingestion runs with cross-process locking, post-run cooldown, exponential failure backoff, and graceful shutdown semantics.

## Responsibilities

* Fixed-delay cooldown between runs (`SCHEDULE_TIME` minutes after the *end* of the previous run, preventing back-to-back catch-up bursts after slow runs)
* In-process thread lock (`run_lock`) + cross-process exclusive lock file (`LOCK_PATH`, default `/data/importer.lock`) with heartbeat updates and stale-lock recovery (`LOCK_STALE_SECONDS`)
* Live atomic status file (`STATUS_PATH`, default `/data/importer_status.json`) recording current state (`idle`, `running`, `error`, `stopped`), active `doc_id`/`chunk`, counters, and `next_eligible_run_at`
* Exponential backoff on failures up to `FAILURE_BACKOFF_MAX_SECONDS`
* Inter-chunk pacing (`CHUNK_DELAY_SECONDS`) and optional batch cap (`MAX_DOCS_PER_RUN`)
* Early exit if stop event is set (signal handler) between documents and chunks

## Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Main as main.py
    participant S as Scheduler
    participant Guard as ProcessingLock / Status
    participant DP as DocumentProcessor
    participant SM as StateManager

    Main->>S: initialize(processor)
    loop Every poll tick (1s)
        S->>S: stop_event set or cooldown active?
        alt Cooldown / Shutdown
            S-->>S: Wait
        else Eligible
            S->>Guard: acquire run_lock + LOCK_PATH
            alt Lock Busy
                S-->>S: Log skip
            else Acquired
                S->>Guard: mark_running(run_id)
                S->>DP: run_main_process()
                DP->>Guard: refresh heartbeat & progress per chunk
                DP->>SM: update_last_id/hash
                DP-->>S: run complete
                S->>Guard: set post-run cooldown / mark_finished
                S->>Guard: release locks
            end
        end
    end
```

## Locking & Anti-Overload Strategy

* **In-process lock**: `threading.Lock` prevents overlapping ticks within the same process.
* **Cross-process lock**: `ProcessingLock` atomically creates `LOCK_PATH` with PID, host, and `heartbeat_at`. Active slow runs refresh the heartbeat before and after each chunk; crashed locks older than `LOCK_STALE_SECONDS` are automatically reclaimed.
* **Fixed-delay + Backoff**: Next run eligibility is computed after the current run finishes (`SCHEDULE_TIME * 60` seconds on success, exponential backoff on failure up to `FAILURE_BACKOFF_MAX_SECONDS`).

## Shutdown

* Signal handler sets `stop_event`
* Scheduler loop exits wait immediately on shutdown
* `DocumentProcessor` checks `stop_event` before each document and each chunk; interrupted documents are not finalized in `state.json` so they resume cleanly on restart.
