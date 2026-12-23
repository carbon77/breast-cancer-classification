"""Check a running Compose API with a synthetic PNG."""

import argparse
import time
from math import isclose

import httpx
from busi_core import CLASSES
from busi_core.images.limits import MAX_REQUEST_BYTES, UPLOAD_TOO_LARGE

from tests.fixture_model import fixture_png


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
        "/models/predict",
        headers={"Content-Type": "multipart/form-data; boundary=busi"},
        content=multipart(),
    )
    assert "content-length" not in request.headers
    response = client.send(request)
    assert response.status_code == 413, response.text
    assert response.json() == {"detail": UPLOAD_TOO_LARGE}, response.text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.api, timeout=30, trust_env=False) as client:
        client.get("/health").raise_for_status()
        info = client.get("/models/info")
        info.raise_for_status()
        response = client.post(
            "/models/predict",
            files={"file": ("synthetic.png", fixture_png(), "image/png")},
        )
        deadline = time.monotonic() + 120
        while response.status_code == 202 and time.monotonic() < deadline:
            time.sleep(0.25)
            response = client.get(response.json()["status_url"])
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["model_version"] == info.json()["model_version"], result
        assert result["predicted_class"] in CLASSES, result
        assert set(result["probabilities"]) == set(CLASSES), result
        assert isclose(sum(result["probabilities"].values()), 1.0), result
        check_streaming_limit(client)


if __name__ == "__main__":
    main()
