from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time

from hdrag.llm import LLMBackend, LLMClient
from hdrag.pipeline import _execute_experiment_jobs


class CountingBackend(LLMBackend):
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def generate(self, system: str, user: str, purpose: str):
        del system, user, purpose
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        content = (
            '{"has_requirement":"no","category":"none","who":"",'
            '"what":"","why":"","user_story":"","confidence":0.8}'
        )
        return content, 1, 1, None


class EmptyThenValidBackend(LLMBackend):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system: str, user: str, purpose: str):
        del system, user, purpose
        self.calls += 1
        if self.calls == 1:
            return "", 1, 1200, {"id": "truncated"}
        return "usable summary", 1, 4, {"id": "complete"}


class EmptyBackend(LLMBackend):
    def generate(self, system: str, user: str, purpose: str):
        del system, user, purpose
        return "", 1, 1200, {"id": "truncated"}


def test_global_request_semaphore_caps_nested_concurrency(tmp_path) -> None:
    backend = CountingBackend()
    client = LLMClient(
        backend=backend,
        model_name="test_model",
        model_id="test_model",
        endpoint_id="test_endpoint",
        cache_dir=tmp_path,
        retries=0,
        cache_enabled=False,
        request_semaphore=threading.BoundedSemaphore(2),
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda index: client.generate("system", str(index), "classification"),
                range(8),
            )
        )
    assert all(result.error is None for result in results)
    assert backend.peak == 2


def test_empty_response_is_retried_and_only_valid_result_is_cached(tmp_path) -> None:
    backend = EmptyThenValidBackend()
    client = LLMClient(
        backend=backend,
        model_name="test_model",
        model_id="test_model",
        endpoint_id="test_endpoint",
        cache_dir=tmp_path,
        retries=1,
        cache_enabled=True,
    )

    result = client.generate("system", "user", "summary")
    cached = client.generate("system", "user", "summary")

    assert result.content == "usable summary"
    assert result.valid_json is True
    assert cached.cached is True
    assert backend.calls == 2
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_exhausted_empty_response_is_not_cached(tmp_path) -> None:
    client = LLMClient(
        backend=EmptyBackend(),
        model_name="test_model",
        model_id="test_model",
        endpoint_id="test_endpoint",
        cache_dir=tmp_path,
        retries=0,
        cache_enabled=True,
    )

    result = client.generate("system", "user", "summary")

    assert result.valid_json is False
    assert result.error == "RuntimeError: empty response"
    assert not list(tmp_path.glob("*.json"))


def test_parallel_experiment_jobs_preserve_declared_order(tmp_path) -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    def worker(job: tuple[str, str, int]) -> Path:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02 * (5 - job[2]))
        with lock:
            active -= 1
        return tmp_path / f"{job[1]}_{job[2]}"

    jobs = [("model", f"method_{index}", index) for index in range(1, 5)]
    outputs = _execute_experiment_jobs(jobs, parallel_jobs=4, worker=worker)
    assert peak > 1
    assert outputs == [tmp_path / f"method_{index}_{index}" for index in range(1, 5)]
