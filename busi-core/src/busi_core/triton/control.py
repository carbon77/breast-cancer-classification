"""Coordinate model selection, loading and switching across workers."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from urllib.error import URLError

from asyncpg import Pool
from fastapi import HTTPException

from ..db.connection import DatabaseConnection
from ..db.locks import lock
from ..db.models import model_name, save_overload, save_preferred_model
from .catalog import (
    ModelEntry,
    ModelMetadata,
    adaptive_enabled,
    default_model,
    metadata,
)
from .client import command, ready


async def active(db: DatabaseConnection | Pool) -> str:
    query = "effective_model" if adaptive_enabled() else "active_model"
    return await model_name(db, query) or default_model()


async def set_overload(
    db: DatabaseConnection, models: Mapping[str, ModelEntry], enabled: bool
) -> str:
    async with lock(db, "switch"):
        name = (
            "baseline"
            if enabled
            else (await model_name(db, "active_model") or default_model())
        )
        await ensure_loaded(db, models[name]["model_version"])
        await save_overload(db, enabled)
    return name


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
    while True:
        name = await active(db)
        entry = models[name]
        async with lock(db, "inference:" + entry["model_version"], shared=True):
            # A switch may have published and unloaded this model before we got the lock.
            if await active(db) != name:
                continue
            yield entry
            return


async def switch(
    db: DatabaseConnection, models: Mapping[str, ModelEntry], name: str
) -> ModelMetadata:
    if name not in models:
        raise HTTPException(404, "Unknown model")
    version = models[name]["model_version"]
    async with lock(db, "switch"):
        try:
            await ensure_loaded(db, version)
            await save_preferred_model(db, name)
            # Also finish cleanup interrupted by a previous process restart.
            for entry in models.values():
                old = entry["model_version"]
                # Keep the fallback ready even when the preferred model is changed.
                if old != version and not (
                    adaptive_enabled() and old == models["baseline"]["model_version"]
                ):
                    async with lock(db, "inference:" + old):
                        if await asyncio.to_thread(ready, old):
                            await asyncio.to_thread(command, old, "unload")
        except (URLError, OSError, RuntimeError) as error:
            raise HTTPException(503, "Triton model management unavailable") from error
    return metadata(models[name])
