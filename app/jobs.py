"""Dead-simple in-process background jobs.

A button click starts a job and returns immediately; the UI polls /job/{id}
for status. This is the seam where a real queue (Celery/RQ) would slot in
later for Tier 1 fine-tuning runs.
"""
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"          # running | done | error
    done: int = 0
    total: int = 0
    message: str = ""
    result: dict | None = None
    error: str | None = None
    log: list[str] = field(default_factory=list)


class JobRegistry:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, kind: str, fn: Callable[[Callable], dict]) -> Job:
        job = Job(id=str(uuid.uuid4()), kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def progress(done: int, total: int, message: str = ""):
            job.done, job.total = done, total
            if message:
                job.message = message
                job.log.append(message)

        def run():
            try:
                job.result = fn(progress)
                job.status = "done"
                job.message = job.message or "done"
            except Exception as e:  # noqa: BLE001
                job.status = "error"
                job.error = f"{e}"
                job.log.append("ERROR: " + traceback.format_exc(limit=3))

        threading.Thread(target=run, daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)


registry = JobRegistry()
