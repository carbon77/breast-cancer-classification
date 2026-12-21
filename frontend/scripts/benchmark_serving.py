"""Измерить инференс и HTTP-задержку BUSI в отдельном JVM-процессе."""

import argparse
import asyncio
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from socket import socket
from statistics import mean
from subprocess import STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryFile
from time import perf_counter

import httpx
import numpy as np
import psutil

from model_prep.prepare_model import DEFAULT_CONFIG_PATH

DEFAULT_JAR = Path(__file__).resolve().parents[2] / "serving/build/libs/busi-api.jar"


def latency_ms(samples: list[float]) -> dict[str, float] | None:
    if not samples:
        return None
    p50, p95 = np.percentile(samples, (50, 95))
    return {"mean": mean(samples), "p50": float(p50), "p95": float(p95)}


async def wait_for_health(
    client: httpx.AsyncClient, server: Popen, version: str
) -> None:
    deadline = perf_counter() + 45
    while server.poll() is None and perf_counter() < deadline:
        try:
            health = await client.get("/health", timeout=1)
            if health.status_code == 200 and health.json() == {"status": "ok"}:
                info = await client.get("/model-info")
                info.raise_for_status()
                if info.json()["model_version"] != version:
                    raise RuntimeError("HTTP API загрузил другую версию модели.")
                return
        except httpx.RequestError:
            pass
        await asyncio.sleep(0.2)
    raise RuntimeError("HTTP API не ответил на /health.")


async def inference_counters(client: httpx.AsyncClient) -> tuple[float, float]:
    metrics = await client.get("/metrics")
    metrics.raise_for_status()
    values = {}
    for line in metrics.text.splitlines():
        if line.startswith(
            (
                "busi_inference_duration_seconds_sum ",
                "busi_inference_duration_seconds_count ",
            )
        ):
            name, value = line.split()
            values[name.rsplit("_", 1)[1]] = float(value)
    return values.get("sum", 0), values.get("count", 0)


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
                    "/api/v1/predict",
                    files={
                        "file": ("scan.png", images[index % len(images)], "image/png")
                    },
                )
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


async def measure_http(
    url: str, server: Popen, args: argparse.Namespace, version: str
) -> list[dict]:
    images = [path.read_bytes() for path in args.image]
    process = psutil.Process(server.pid)
    runs = []
    for concurrency in args.concurrency:
        limits = httpx.Limits(
            max_connections=concurrency, max_keepalive_connections=concurrency
        )
        async with httpx.AsyncClient(
            base_url=url, limits=limits, timeout=30, trust_env=False
        ) as client:
            if not runs:
                await wait_for_health(client, server, version)
            _, warmup_errors = await request_batch(
                client, images, version, args.warmup, concurrency
            )
            inference_before, count_before = await inference_counters(client)
            rss = [process.memory_info().rss]

            async def sample_rss() -> None:
                while True:
                    await asyncio.sleep(0.1)
                    rss.append(process.memory_info().rss)

            sampler = asyncio.create_task(sample_rss())
            try:
                cpu_before = process.cpu_times()
                started = perf_counter()
                samples, errors = await request_batch(
                    client, images, version, args.requests, concurrency
                )
                elapsed = perf_counter() - started
                cpu_after = process.cpu_times()
                rss.append(process.memory_info().rss)
            finally:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
            inference_after, count_after = await inference_counters(client)

        cpu_seconds = (
            cpu_after.user - cpu_before.user + cpu_after.system - cpu_before.system
        )
        runs.append(
            {
                "concurrency": concurrency,
                "requests": args.requests,
                "successes": len(samples),
                "warmup_errors": dict(warmup_errors),
                "errors": dict(errors),
                "latency_ms": latency_ms(samples),
                "inference_mean_ms": (
                    (inference_after - inference_before)
                    * 1000
                    / (count_after - count_before)
                    if count_after > count_before
                    else None
                ),
                "elapsed_seconds": elapsed,
                "successful_requests_per_second": len(samples) / elapsed,
                "server_cpu_percent_one_core": cpu_seconds / elapsed * 100,
                "server_rss_at_start_mib": rss[0] / 1024**2,
                "server_peak_rss_mib": max(rss) / 1024**2,
            }
        )
    return runs


def run_http(args: argparse.Namespace, version: str) -> list[dict]:
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    java = "java.exe" if os.name == "nt" else "java"
    if java_home := os.environ.get("JAVA_HOME"):
        java = str(Path(java_home) / "bin" / java)
    command = [
        java,
        "--enable-native-access=ALL-UNNAMED",
        "-Djava.awt.headless=true",
        "-jar",
        str(args.jar.resolve()),
        "--server.address=127.0.0.1",
        f"--server.port={port}",
    ]
    env = {
        **os.environ,
        "MODEL_CONFIG_PATH": str(args.config.resolve()),
        "MODEL_PATH": "",
        "MODEL_VERSION": version,
    }
    with TemporaryFile() as logs:
        server = Popen(command, env=env, stdout=logs, stderr=STDOUT)
        try:
            return asyncio.run(
                measure_http(f"http://127.0.0.1:{port}", server, args, version)
            )
        except Exception:
            logs.seek(0)
            print(logs.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except TimeoutExpired:
                    server.kill()
                    server.wait()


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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--jar", type=Path, default=DEFAULT_JAR)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    if args.warmup < 0 or args.requests < 1 or min(args.concurrency) < 1:
        parser.error("Нужны положительные --requests и --concurrency, --warmup ≥ 0.")

    if not args.jar.is_file():
        parser.error("Соберите backend через make build или укажите --jar.")
    config = json.loads(args.config.read_bytes())
    model_version = config["model_version"]
    manifest = json.loads((args.config.parent / config["manifest_path"]).read_bytes())
    http = run_http(args, model_version)
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": cpu_name(),
            "logical_cpus": psutil.cpu_count(),
            "ram_mib": psutil.virtual_memory().total / 1024**2,
        },
        "config": str(args.config),
        "images": [str(path) for path in args.image],
        "warmup": args.warmup,
        "requests_per_run": args.requests,
        "model_version": model_version,
        "model_name": manifest.get("model"),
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
