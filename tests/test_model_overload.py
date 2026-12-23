import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from aiokafka import TopicPartition
from busi_core.kafka.topics import JOBS
from busi_core.triton.control import set_overload
from busi_worker import overload


def test_group_lag_uses_all_partitions_and_respects_retention():
    partitions = [TopicPartition(JOBS, number) for number in range(3)]
    reader = Mock()
    reader.partitions_for_topic.return_value = set(range(3))
    reader.committed = AsyncMock(side_effect=dict(zip(partitions, (15, 5, None))).get)
    reader.beginning_offsets = AsyncMock(return_value=dict.fromkeys(partitions, 10))
    reader.end_offsets = AsyncMock(return_value=dict.fromkeys(partitions, 20))

    assert asyncio.run(overload.group_lag(reader)) == 25


def test_switches_only_on_consecutive_samples_and_uses_two_thresholds(monkeypatch):
    class EndOfSamples(Exception):
        pass

    monkeypatch.setattr(overload, "POLL_SECONDS", 0)
    monkeypatch.setattr(overload, "overloaded", AsyncMock(return_value=False))
    change = AsyncMock(side_effect=["baseline", "resnet18"])
    monkeypatch.setattr(overload, "set_overload", change)
    monkeypatch.setattr(
        overload,
        "group_lag",
        AsyncMock(side_effect=[24, 23, 24, 25, 4, 5, 4, 3, EndOfSamples()]),
    )
    mode = Mock()
    lag = Mock()

    with pytest.raises(EndOfSamples):
        asyncio.run(
            overload.observe(
                Mock(), Mock(), {}, overload.LagPolicy(24, 4, 2, 2), lag, mode
            )
        )

    assert [call.args[-1] for call in change.await_args_list] == [True, False]
    assert [call.args for call in mode.set.call_args_list] == [(0,), (1,), (0,)]
    assert [call.args for call in lag.set.call_args_list] == [
        (24,),
        (23,),
        (24,),
        (25,),
        (4,),
        (5,),
        (4,),
        (3,),
    ]


def test_failed_model_load_does_not_publish_overload_mode(monkeypatch):
    db = Mock(execute=AsyncMock())
    monkeypatch.setattr(
        "busi_core.triton.control.ensure_loaded",
        AsyncMock(side_effect=RuntimeError("Model not ready")),
    )
    with pytest.raises(RuntimeError, match="Model not ready"):
        asyncio.run(set_overload(db, {"baseline": {"model_version": "fallback"}}, True))

    assert len(db.execute.await_args_list) == 2  # Acquire and release the switch lock.
