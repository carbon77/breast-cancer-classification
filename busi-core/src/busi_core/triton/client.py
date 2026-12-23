"""Make Triton HTTP requests and manage repository versions."""

import os
from http.client import HTTPResponse
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(
    path: str, data: bytes | None = None, headers: dict[str, str] | None = None
) -> HTTPResponse:
    url = os.getenv("TRITON_URL", "http://triton:8000") + path
    return urlopen(Request(url, data=data, headers=headers or {}), timeout=90)


def ready(version: str) -> bool:
    try:
        with request(f"/v2/models/{version}/versions/1/ready"):
            return True
    except HTTPError as error:
        if error.code not in (400, 404, 503):
            raise
        return False


def command(version: str, action: Literal["load", "unload"]) -> None:
    with request(
        f"/v2/repository/models/{version}/{action}",
        b"{}",
        {"Content-Type": "application/json"},
    ):
        pass
