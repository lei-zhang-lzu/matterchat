"""材料问答异步任务：支持轮询状态与提前取消（客户端不再受单次 HTTP 超时限制）。"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from api.service import MatterChatService

log = logging.getLogger("matterchat-api")


@dataclass
class ChatJob:
    job_id: str
    session_id: str
    question: str
    zh: bool
    use_rag: bool
    status: str = "queued"  # queued | running | done | cancelled | error
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str = ""
    cancel_requested: bool = False


class ChatJobManager:
    def __init__(self, service: MatterChatService) -> None:
        self._service = service
        self._jobs: dict[str, ChatJob] = {}
        self._lock = threading.Lock()
        self._max_jobs = int(__import__("os").environ.get("MATTERCHAT_CHAT_JOB_MAX", "200"))

    def start(
        self,
        session_id: str,
        question: str,
        *,
        zh: bool = True,
        use_rag: bool = False,
    ) -> str:
        job_id = uuid.uuid4().hex
        job = ChatJob(
            job_id=job_id,
            session_id=session_id,
            question=question,
            zh=zh,
            use_rag=use_rag,
        )
        with self._lock:
            self._trim_locked()
            self._jobs[job_id] = job
        threading.Thread(
            target=self._run,
            args=(job_id,),
            daemon=True,
            name=f"matterchat-chat-{job_id[:8]}",
        ).start()
        return job_id

    def get(self, job_id: str) -> ChatJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.status in ("done", "error", "cancelled"):
                return job.status == "cancelled"
            job.cancel_requested = True
            job.status = "cancelled"
            job.finished_at = time.time()
            return True

    def status_dict(self, job: ChatJob) -> dict[str, Any]:
        now = time.time()
        if job.status == "running" and job.started_at:
            elapsed = now - job.started_at
        elif job.finished_at:
            elapsed = job.finished_at - (job.started_at or job.created_at)
        else:
            elapsed = now - job.created_at

        out: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status,
            "elapsed_sec": round(elapsed, 1),
            "question": job.question,
        }
        if job.status == "done" and job.result:
            out["result"] = job.result
        if job.status == "error":
            out["error"] = job.error
        return out

    def _trim_locked(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        finished = [
            (jid, j)
            for jid, j in self._jobs.items()
            if j.status in ("done", "cancelled", "error")
        ]
        finished.sort(key=lambda x: x[1].finished_at or x[1].created_at)
        for jid, _ in finished[: max(0, len(self._jobs) - self._max_jobs + 1)]:
            del self._jobs[jid]

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.cancel_requested:
                if job:
                    job.status = "cancelled"
                    job.finished_at = time.time()
                return
            job.status = "running"
            job.started_at = time.time()

        try:
            result = self._service.chat(
                job.session_id,
                job.question,
                zh=job.zh,
                use_rag=job.use_rag,
            )
        except Exception as e:  # noqa: BLE001
            log.exception("chat job %s failed", job_id[:8])
            with self._lock:
                job = self._jobs.get(job_id)
                if not job or job.cancel_requested:
                    if job:
                        job.status = "cancelled"
                        job.finished_at = time.time()
                    return
                job.status = "error"
                job.error = str(e)
                job.finished_at = time.time()
            return

        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if job.cancel_requested:
                job.status = "cancelled"
                job.finished_at = time.time()
                return
            job.result = result
            job.status = "done"
            job.finished_at = time.time()
