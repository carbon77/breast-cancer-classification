"""Проверка живого HTTP-сервиса на синтетическом ONNX-артефакте."""

import os
import sys
import time
from math import isclose
from socket import socket
from subprocess import STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryFile

import httpx
from busi_api.standalone import MAX_REQUEST_BYTES, UPLOAD_TOO_LARGE

from busi import CLASSES
from tests.fixture_model import FIXTURE_CONFIG, FIXTURE_VERSION, fixture_png


def wait_for_health(client: httpx.Client, process: Popen) -> None:
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        try:
            response = client.get("/health")
            if response.status_code == 200:
                assert response.json() == {"status": "ok"}
                return
        except httpx.ConnectError:
            pass
        time.sleep(0.2)
    raise RuntimeError("API не ответил на /health.")


def check_streaming_limit(client: httpx.Client) -> None:
    def multipart():
        yield (
            b'--busi\r\nContent-Disposition: form-data; name="file"; filename="scan.png"'
            b"\r\nContent-Type: image/png\r\n\r\n"
        )
        chunk = b"\x00" * 64 * 1024
        for _ in range(MAX_REQUEST_BYTES // len(chunk)):
            yield chunk
        yield b"\r\n--busi--\r\n"

    request = client.build_request(
        "POST",
        "/api/v1/predict",
        headers={"Content-Type": "multipart/form-data; boundary=busi"},
        content=multipart(),
    )
    assert "content-length" not in request.headers
    response = client.send(request)
    assert response.status_code == 413, response.text
    assert response.json() == {"detail": UPLOAD_TOO_LARGE}, response.text


def main() -> None:
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "busi_api.standalone:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-access-log",
    ]
    env = {
        **os.environ,
        "MODEL_CONFIG_PATH": str(FIXTURE_CONFIG),
        "MODEL_PATH": "",
        "MODEL_VERSION": FIXTURE_VERSION,
    }
    with TemporaryFile() as output:
        process = Popen(command, env=env, stdout=output, stderr=STDOUT)
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False
            ) as client:
                wait_for_health(client, process)
                response = client.post(
                    "/api/v1/predict",
                    files={"file": ("synthetic.png", fixture_png(), "image/png")},
                )
                response.raise_for_status()
                result = response.json()
                assert result["predicted_class"] == "malignant", result
                assert result["model_version"] == FIXTURE_VERSION, result
                assert set(result["probabilities"]) == set(CLASSES), result
                assert isclose(sum(result["probabilities"].values()), 1.0), result
                check_streaming_limit(client)
        except Exception:
            output.seek(0)
            print(output.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except TimeoutExpired:
                    process.kill()
                    process.wait()
    print(f"CPU smoke passed with {FIXTURE_VERSION}")


if __name__ == "__main__":
    main()
