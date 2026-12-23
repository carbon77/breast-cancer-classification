"""Измерить время ответа работающего HTTP API BUSI через Triton."""

import argparse
import asyncio
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx
import numpy as np
import psutil


def latency_ms(samples: list[float]) -> dict[str, float] | None:
    if not samples:
        return None
    p50, p95 = np.percentile(samples, (50, 95))
    return {"mean": mean(samples), "p50": float(p50), "p95": float(p95)}


async def request_batch(
    client: httpx.AsyncClient,
    images: list[bytes],
    version: str,
    count: int,
    concurrency: int,
) -> tuple[list[float], Counter[str]]:
    samples = []
    errors: Counter[str] = Counter()

    async def worker(indices: range) -> None:
        for index in indices:
            try:
                started = perf_counter()
                response = await client.post(
                    "/models/predict",
                    files={
                        "file": ("scan.png", images[index % len(images)], "image/png")
                    },
                )
                deadline = started + 120
                while response.status_code == 202 and perf_counter() < deadline:
                    await asyncio.sleep(0.25)
                    response = await client.get(response.json()["status_url"])
                elapsed_ms = (perf_counter() - started) * 1000
                if response.status_code != 200:
                    errors[f"HTTP {response.status_code}"] += 1
                elif response.json().get("model_version") != version:
                    errors["unexpected_model_version"] += 1
                else:
                    samples.append(elapsed_ms)
            except (httpx.RequestError, ValueError) as error:
                errors[type(error).__name__] += 1

    await asyncio.gather(
        *(
            worker(range(worker_id, count, concurrency))
            for worker_id in range(concurrency)
        )
    )
    return samples, errors


async def measure_http(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    images = [path.read_bytes() for path in args.image]
    runs = []
    async with httpx.AsyncClient(
        base_url=args.api, timeout=60, trust_env=False
    ) as client:
        client_response = await client.get("/health")
        client_response.raise_for_status()
        info = await client.get("/models/info")
        info.raise_for_status()
        model = info.json()
        version = model["model_version"]
        for concurrency in args.concurrency:
            _, warmup_errors = await request_batch(
                client, images, version, args.warmup, concurrency
            )
            started = perf_counter()
            samples, errors = await request_batch(
                client, images, version, args.requests, concurrency
            )
            elapsed = perf_counter() - started
            runs.append(
                {
                    "concurrency": concurrency,
                    "requests": args.requests,
                    "successes": len(samples),
                    "warmup_errors": dict(warmup_errors),
                    "errors": dict(errors),
                    "latency_ms": latency_ms(samples),
                    "elapsed_seconds": elapsed,
                    "successful_requests_per_second": len(samples) / elapsed,
                }
            )
    return model, runs


def cpu_name() -> str:
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        with cpu_info.open(encoding="utf-8") as cpu:
            for line in cpu:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    if args.warmup < 0 or args.requests < 1 or min(args.concurrency) < 1:
        parser.error("Нужны положительные --requests и --concurrency, --warmup ≥ 0.")

    model, http = asyncio.run(measure_http(args))
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "client_environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": cpu_name(),
            "logical_cpus": psutil.cpu_count(),
            "ram_mib": psutil.virtual_memory().total / 1024**2,
        },
        "api": args.api,
        "images": [str(path) for path in args.image],
        "warmup": args.warmup,
        "requests_per_run": args.requests,
        "model": model,
        "http": http,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if any(run["errors"] or run["warmup_errors"] for run in http):
        sys.exit(f"HTTP-запросы завершились с ошибками. Отчёт: {args.output}")
    print(f"Отчёт: {args.output}")


if __name__ == "__main__":
    main()
