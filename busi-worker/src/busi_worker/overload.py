"""Use the baseline while the Kafka worker group has a sustained backlog."""

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass

from aiokafka import AIOKafkaConsumer, TopicPartition
from asyncpg import Pool
from busi_core.db.connection import DatabaseConnection
from busi_core.db.models import overloaded
from busi_core.db.queries import query_resolver
from busi_core.kafka.topics import JOBS
from busi_core.triton.catalog import ModelEntry
from busi_core.triton.control import set_overload
from prometheus_client import Gauge

POLL_SECONDS = 2
MONITOR_LOCK = "monitor:model-overload"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LagPolicy:
    """Пороги в заданиях и число последовательных замеров для каждого перехода."""

    high: int
    low: int
    high_samples: int
    low_samples: int

    @classmethod
    def from_env(cls) -> "LagPolicy":
        """Прочитать настройки из окружения и проверить пороги до пуска воркера.

        По умолчанию переход на baseline требует трёх замеров с lag ≥ 24,
        а возврат — десяти замеров с lag ≤ 4. Нижний порог должен быть
        неотрицательным и строго ниже верхнего. Число замеров должно быть
        положительным. Неверные значения приводят к ValueError.
        """
        policy = cls(
            high=int(os.getenv("BUSI_MODEL_LAG_HIGH", "24")),
            low=int(os.getenv("BUSI_MODEL_LAG_LOW", "4")),
            high_samples=int(os.getenv("BUSI_MODEL_LAG_HIGH_SAMPLES", "3")),
            low_samples=int(os.getenv("BUSI_MODEL_LAG_LOW_SAMPLES", "10")),
        )
        if not (0 <= policy.low < policy.high):
            raise ValueError("Model lag thresholds must satisfy 0 <= low < high")
        if min(policy.high_samples, policy.low_samples) < 1:
            raise ValueError("Model lag sample counts must be positive")
        return policy


async def group_lag(reader: AIOKafkaConsumer) -> int:
    """Подсчитать задания после последнего commit по всем партициям busi.jobs.

    Из конечного offset каждой партиции вычитается следующий сохранённый
    offset группы. Если commit ещё не было или Kafka уже удалила старые
    записи, отсчёт начинается с первого доступного offset. Отрицательная
    разница считается нулём. Учитываются и задания в работе без commit.
    Отсутствие метаданных или сбой Kafka прерывают замер.
    """
    partitions = reader.partitions_for_topic(JOBS)
    if not partitions:
        raise RuntimeError(f"No partition metadata for {JOBS}")
    # Include every partition, not just the ones assigned to this replica.
    topic_partitions = [TopicPartition(JOBS, number) for number in partitions]
    starts = await reader.beginning_offsets(topic_partitions)
    committed = {tp: await reader.committed(tp) for tp in topic_partitions}
    ends = await reader.end_offsets(topic_partitions)
    return sum(
        max(0, ends[tp] - max(starts[tp], committed[tp] or 0))
        for tp in topic_partitions
    )


async def observe(
    db: DatabaseConnection,
    reader: AIOKafkaConsumer,
    models: Mapping[str, ModelEntry],
    policy: LagPolicy,
    lag_metric: Gauge,
    mode_metric: Gauge,
) -> None:
    """Следить за lag и переключать модель после серии успешных замеров.

    Начальный режим читается из PostgreSQL. В обычном режиме считаются
    замеры на верхнем пороге или выше, в режиме baseline — на нижнем или
    ниже. Замер вне нужного диапазона сбрасывает счётчик. Тайм-аут измерения
    составляет пять секунд, пауза между замерами — две секунды.

    Переход публикуется после загрузки целевой модели в Triton. Только
    после этого обновляется метрика режима. Если измерение или переход
    завершились ошибкой, monitor перезапустит цикл с сохранённого режима
    и нулевого счётчика.
    """
    fallback = await overloaded(db)
    mode_metric.set(int(fallback))
    samples = 0
    while True:
        async with asyncio.timeout(5):
            lag = await group_lag(reader)
        lag_metric.set(lag)
        beyond_threshold = lag <= policy.low if fallback else lag >= policy.high
        samples = samples + 1 if beyond_threshold else 0
        if samples >= (policy.low_samples if fallback else policy.high_samples):
            target = not fallback
            name = await set_overload(db, models, target)
            fallback = target
            mode_metric.set(int(fallback))
            samples = 0
            logger.info("Model switched to %s (group lag: %s)", name, lag)
        await asyncio.sleep(POLL_SECONDS)


async def monitor(
    pool: Pool,
    reader: AIOKafkaConsumer,
    models: Mapping[str, ModelEntry],
    policy: LagPolicy,
    lag_metric: Gauge,
    mode_metric: Gauge,
) -> None:
    """Запускать наблюдение в одном воркере, пока он держит блокировку PostgreSQL.

    Воркеры пытаются получить один и тот же advisory lock. Получивший его
    держит соединение из пула во время observe. Остальные повторяют попытку
    после паузы. При сбое или отмене блокировка освобождается, а метрики
    экземпляра получают NaN. Следующий контроллер считывает последний
    опубликованный режим из базы.
    """
    while True:
        try:
            async with pool.acquire() as db:
                # The session lock elects one controller across worker replicas.
                locked = await db.fetchval(
                    query_resolver.resolve("try_lock_model"), MONITOR_LOCK
                )
                if locked:
                    try:
                        await observe(
                            db, reader, models, policy, lag_metric, mode_metric
                        )
                    finally:
                        await db.execute(
                            query_resolver.resolve("unlock_model"), MONITOR_LOCK
                        )
        except Exception:
            logger.exception("Model lag monitoring interrupted")
        finally:
            lag_metric.set(float("nan"))
            mode_metric.set(float("nan"))
        await asyncio.sleep(POLL_SECONDS)
