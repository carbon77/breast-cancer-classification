"""Triton lifecycle shared by the API and Kafka consumers."""

import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import HTTPException


def catalog():
    path = Path(os.getenv("TRITON_CATALOG", "/models/catalog.json"))
    models = json.loads(path.read_text(encoding="utf-8"))
    if os.getenv("TRITON_DEFAULT_MODEL", "baseline") not in models:
        raise ValueError("TRITON_DEFAULT_MODEL is missing from the release catalog")
    return models


def metadata(entry):
    return dict(
        model_name=entry["model"],
        model_version=entry["model_version"],
        classes=entry["preprocessing"]["classes"],
        heatmap_available=bool(entry["heatmap"]),
    )


def request(path, data=None, headers=None):
    url = os.getenv("TRITON_URL", "http://triton:8000") + path
    return urlopen(Request(url, data=data, headers=headers or {}), timeout=90)


def ready(version):
    try:
        with request(f"/v2/models/{version}/versions/1/ready"):
            return True
    except HTTPError as error:
        if error.code not in (400, 404, 503):
            raise
        return False


def command(version, action):
    with request(
        f"/v2/repository/models/{version}/{action}",
        b"{}",
        {"Content-Type": "application/json"},
    ):
        pass


@asynccontextmanager
async def lock(db, key, *, shared=False):
    # Session locks span the short autocommit statements that publish a switch.
    suffix = "_shared" if shared else ""
    await db.execute(f"SELECT pg_advisory_lock{suffix}(hashtextextended($1,1))", key)
    try:
        yield
    finally:
        await db.execute(
            f"SELECT pg_advisory_unlock{suffix}(hashtextextended($1,1))", key
        )


async def active(db):
    return await db.fetchval(
        "SELECT name FROM active_model WHERE singleton"
    ) or os.getenv("TRITON_DEFAULT_MODEL", "baseline")


async def ensure_loaded(db, version):
    async with lock(db, "load:" + version):
        if not await asyncio.to_thread(ready, version):
            await asyncio.to_thread(command, version, "load")
            if not await asyncio.to_thread(ready, version):
                raise RuntimeError(f"Triton model {version} is unavailable")


@asynccontextmanager
async def selected(db, models):
    async with AsyncExitStack() as lease:
        async with lock(db, "selection", shared=True):
            entry = models[await active(db)]
            version = entry["model_version"]
            await lease.enter_async_context(
                lock(db, "inference:" + version, shared=True)
            )
        yield entry


async def switch(db, models, name):
    if name not in models:
        raise HTTPException(404, "Unknown model")
    version = models[name]["model_version"]
    async with lock(db, "switch"):
        try:
            await ensure_loaded(db, version)
            async with lock(db, "selection"):
                await db.execute(
                    """INSERT INTO active_model(singleton,name) VALUES(true,$1)
                    ON CONFLICT(singleton) DO UPDATE SET name=EXCLUDED.name""",
                    name,
                )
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
