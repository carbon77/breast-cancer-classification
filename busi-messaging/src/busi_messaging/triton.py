"""Triton lifecycle shared by the API and Kafka consumers."""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from http.client import HTTPResponse
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from asyncpg import Pool
from fastapi import HTTPException
from typing_extensions import TypedDict

from .database import DatabaseConnection
from .queries import query_resolver


class Preprocessing(TypedDict):
    channels: str
    classes: list[str]
    interpolation: str
    mean: list[float]
    size: list[int]
    std: list[float]


class ModelEntry(TypedDict):
    model: str
    model_version: str
    input_name: str
    output_name: str
    preprocessing: Preprocessing
    heatmap: dict[str, object] | None


class ModelMetadata(TypedDict):
    model_name: str
    model_version: str
    classes: list[str]
    heatmap_available: bool


def catalog() -> dict[str, ModelEntry]:
    path = Path(os.getenv("TRITON_CATALOG", "/models/catalog.json"))
    models: dict[str, ModelEntry] = json.loads(path.read_text(encoding="utf-8"))
    if os.getenv("TRITON_DEFAULT_MODEL", "baseline") not in models:
        raise ValueError("TRITON_DEFAULT_MODEL is missing from the release catalog")
    return models


def metadata(entry: ModelEntry) -> ModelMetadata:
    return ModelMetadata(
        model_name=entry["model"],
        model_version=entry["model_version"],
        classes=entry["preprocessing"]["classes"],
        heatmap_available=bool(entry["heatmap"]),
    )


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


@asynccontextmanager
async def lock(
    db: DatabaseConnection, key: str, *, shared: bool = False
) -> AsyncIterator[None]:
    # Session locks span the short autocommit statements that publish a switch.
    acquire, release = (
        ("lock_model_shared", "unlock_model_shared")
        if shared
        else ("lock_model", "unlock_model")
    )
    await db.execute(query_resolver.resolve(acquire), key)
    try:
        yield
    finally:
        await db.execute(query_resolver.resolve(release), key)


async def active(db: DatabaseConnection | Pool) -> str:
    name: str | None = await db.fetchval(query_resolver.resolve("active_model"))
    return name or os.getenv("TRITON_DEFAULT_MODEL", "baseline")


async def ensure_loaded(db: DatabaseConnection, version: str) -> None:
    async with lock(db, "load:" + version):
        if not await asyncio.to_thread(ready, version):
            await asyncio.to_thread(command, version, "load")
            if not await asyncio.to_thread(ready, version):
                raise RuntimeError(f"Triton model {version} is unavailable")


@asynccontextmanager
async def selected(
    db: DatabaseConnection, models: Mapping[str, ModelEntry]
) -> AsyncIterator[ModelEntry]:
    async with AsyncExitStack() as lease:
        async with lock(db, "selection", shared=True):
            entry = models[await active(db)]
            version = entry["model_version"]
            await lease.enter_async_context(
                lock(db, "inference:" + version, shared=True)
            )
        yield entry


async def switch(
    db: DatabaseConnection, models: Mapping[str, ModelEntry], name: str
) -> ModelMetadata:
    if name not in models:
        raise HTTPException(404, "Unknown model")
    version = models[name]["model_version"]
    async with lock(db, "switch"):
        try:
            await ensure_loaded(db, version)
            async with lock(db, "selection"):
                await db.execute(query_resolver.resolve("set_active_model"), name)
            # Also finish cleanup interrupted by a previous process restart.
            for entry in models.values():
                old = entry["model_version"]
                if old != version:
                    async with lock(db, "inference:" + old):
                        if await asyncio.to_thread(ready, old):
                            await asyncio.to_thread(command, old, "unload")
        except (URLError, OSError, RuntimeError) as error:
            raise HTTPException(503, "Triton model management unavailable") from error
    return metadata(models[name])
