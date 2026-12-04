"""Optimization runs as background jobs with status polling.

One run = one or more algorithms on ONE matrix snapshot ("run selected" = one algorithm,
"compare all" = every available one), executed in sequence on a worker thread so a slow QAOA
simulation never blocks the HTTP request. Clients poll GET /api/optimization-runs/{id}.

Run status:  queued -> running -> succeeded | failed | completed_with_errors
Per algorithm: queued -> running -> succeeded | failed

Runs are kept in memory only and are lost when the server restarts.
"""

import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any

from atsp.api.errors import ApiError
from atsp.api.matrices import MatrixSnapshot, now_iso
from atsp.api.schemas import RunRequest

Adapter = Callable[[Any, Any], dict]


@dataclass
class RunRecord:
    id: str
    matrix_id: str
    matrix_order: list[str]
    start_id: str
    algorithms: list[str]
    config: dict
    created_at: str
    status: str = "queued"
    started_at: str | None = None
    finished_at: str | None = None
    steps: dict[str, dict] = field(default_factory=dict)

    def to_json(self, include_results: bool = True) -> dict:
        steps = {
            name: (
                step
                if include_results
                else {key: value for key, value in step.items() if key != "result"}
            )
            for name, step in self.steps.items()
        }
        return {
            "run_id": self.id,
            "matrix_id": self.matrix_id,
            "matrix_order": self.matrix_order,
            "start_id": self.start_id,
            "algorithms": self.algorithms,
            "config": self.config,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "steps": steps,
        }


class InlineExecutor(Executor):
    """Runs a submitted job immediately (tests; no threads)."""

    def submit(self, fn, /, *args, **kwargs):
        fn(*args, **kwargs)


class RunManager:
    def __init__(self, executor: Executor, adapters: dict[str, Adapter]):
        self.executor, self.adapters = executor, adapters
        self._runs: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    def submit(
        self, snapshot: MatrixSnapshot, request: RunRequest, sync: bool = False
    ) -> RunRecord:
        matrix = snapshot.matrix()  # raises 409 for an incomplete matrix
        record = RunRecord(
            id=f"run_{uuid.uuid4().hex[:12]}",
            matrix_id=snapshot.id,
            matrix_order=snapshot.order,
            start_id=snapshot.start_id,
            algorithms=list(request.algorithms),
            config={
                name: request.config.model_dump().get(name, {})
                for name in request.algorithms
            },
            created_at=now_iso(),
            steps={name: {"status": "queued"} for name in request.algorithms},
        )
        with self._lock:
            self._runs[record.id] = record
        configs = {
            "brute_force": None,
            "qaoa": request.config.qaoa,
            "grover": request.config.grover,
        }
        if sync:
            self._execute(record, matrix, configs)
        else:
            self.executor.submit(self._execute, record, matrix, configs)
        return record

    def _execute(self, record: RunRecord, matrix, configs: dict) -> None:
        record.status, record.started_at = "running", now_iso()
        for name in record.algorithms:
            step = record.steps[name]
            step.update(status="running", started_at=now_iso())
            try:
                step["result"] = self.adapters[name](matrix, configs[name])
                step["status"] = "succeeded"
            except ApiError as error:
                step.update(status="failed", error=error.message, error_code=error.code)
            # Any solver failure must reach the client as a failed step, not kill the job.
            except Exception as error:  # noqa: BLE001
                step.update(
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                    error_code="algorithm_failed",
                    traceback=traceback.format_exc(limit=5),
                )
            step["finished_at"] = now_iso()
        _fill_gaps(record)
        outcomes = {step["status"] for step in record.steps.values()}
        record.status = (
            "succeeded"
            if outcomes == {"succeeded"}
            else "failed"
            if outcomes == {"failed"}
            else "completed_with_errors"
        )
        record.finished_at = now_iso()

    def get(self, run_id: str) -> RunRecord:
        with self._lock:
            record = self._runs.get(run_id)
        if record is None:
            raise ApiError(404, "run_not_found", f"No optimization run {run_id!r}.")
        return record

    def list(self) -> list[RunRecord]:
        with self._lock:
            return sorted(self._runs.values(), key=lambda r: r.created_at, reverse=True)


def _fill_gaps(record: RunRecord) -> None:
    """Grover's gap needs the exact optimum: use this run's Brute Force result if it has one."""
    brute = record.steps.get("brute_force", {}).get("result")
    grover = record.steps.get("grover", {}).get("result")
    if brute and grover and grover.get("distance_km") is not None:
        best = brute["distance_km"]
        grover["optimality_gap_percent"] = (grover["distance_km"] - best) / best * 100
