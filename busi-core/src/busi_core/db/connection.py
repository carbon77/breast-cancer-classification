"""PostgreSQL connection types and pool configuration."""

import os

import asyncpg
from asyncpg.pool import PoolConnectionProxy

DatabaseConnection = asyncpg.Connection | PoolConnectionProxy


def create_pool() -> asyncpg.Pool:
    return asyncpg.create_pool(os.environ["DATABASE_URL"], min_size=1, max_size=10)
