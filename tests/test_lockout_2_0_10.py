"""Regression tests for 2.0.10: unreachable device must not escalate the lockout."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from aiohttp import ClientConnectorError
from aiohttp.client_reqrep import ConnectionKey

from conftest import HomeAssistantError, load

api_mod = load("api")
coord_mod = load("coordinator")


def _api():
    return api_mod.RheemEziSETApi(MagicMock(), "192.0.2.10")


def _connector_error() -> ClientConnectorError:
    key = ConnectionKey("192.0.2.10", 80, False, True, None, None, None)
    return ClientConnectorError(key, OSError(113, "No route to host"))


def _wrapped(err: BaseException) -> HomeAssistantError:
    # _throttled_get_json raises HomeAssistantError(...) from the transport error
    try:
        raise HomeAssistantError("rheem_eziset - Request failed for getInfo.cgi") from err
    except HomeAssistantError as wrapped:
        return wrapped


def _arm_lockout(api, level: int) -> None:
    api._lockout_level = level
    api._lockout_until_monotonic = time.monotonic() - 1  # just expired
    api._health_check_pending = True


def test_connection_error_in_health_check_keeps_lockout_level_and_sets_backoff():
    api = _api()
    _arm_lockout(api, 1)

    async def boom(*a, **k):
        raise _wrapped(_connector_error())

    api._enqueue_request = boom
    ok = asyncio.run(api._health_check_after_lockout())
    assert ok is False
    assert api._lockout_level == 1, "connection error must not escalate the lockout level"
    assert api._health_check_pending is True
    assert api._connection_failures == 1
    assert api._connection_backoff_until > time.monotonic()
    assert api._connection_backoff_until - time.monotonic() <= 5.0 + 0.1
    # no new device lockout armed
    assert api._lockout_until_monotonic < time.monotonic()


def test_connection_backoff_not_double_counted_when_already_applied():
    api = _api()
    _arm_lockout(api, 0)
    api._connection_failures = 1
    api._connection_backoff_until = time.monotonic() + 4.0  # already set by _throttled_get_json

    async def boom(*a, **k):
        raise _wrapped(_connector_error())

    api._enqueue_request = boom
    asyncio.run(api._health_check_after_lockout())
    assert api._connection_failures == 1


@pytest.mark.parametrize("start_level", [0, 1, 2, 3])
def test_device_error_still_escalates_but_never_beyond_60s(start_level):
    # 2.0.11: a timed-out probe no longer escalates (see test_lockout_2_0_11); a device-side
    # error (HTTP 5xx) still does, capped at HEALTH_CHECK_MAX_LOCKOUT_S.
    api = _api()
    _arm_lockout(api, start_level)

    async def boom(*a, **k):
        raise HomeAssistantError("rheem_eziset - HTTP 500 for getInfo.cgi")

    api._enqueue_request = boom
    before = time.monotonic()
    ok = asyncio.run(api._health_check_after_lockout())
    assert ok is False
    assert api._lockout_level == min(start_level + 1, len(api.COOLDOWN_SCHEDULE_S) - 1)
    remaining = api._lockout_until_monotonic - before
    assert 0 < remaining <= 60.0 + 0.5


def test_is_connection_error_classification():
    assert api_mod.RheemEziSETApi._is_connection_error(_wrapped(_connector_error()))
    assert api_mod.RheemEziSETApi._is_connection_error(ConnectionRefusedError())
    assert not api_mod.RheemEziSETApi._is_connection_error(_wrapped(asyncio.TimeoutError()))
    assert not api_mod.RheemEziSETApi._is_connection_error(HomeAssistantError("HTTP 500 for getInfo.cgi"))
    assert not api_mod.RheemEziSETApi._is_connection_error(ValueError("bad json"))


def test_async_get_data_raises_fast_when_unreachable_without_full_poll():
    api = _api()
    _arm_lockout(api, 2)
    calls = []

    async def boom(path, **k):
        calls.append(path)
        raise _wrapped(_connector_error())

    api._enqueue_request = boom
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api.async_get_data())
    assert calls == ["getInfo.cgi"], "only the cheap probe should be sent while unreachable"


class _FakeApi:
    def __init__(self, results):
        self._results = list(results)

    def set_post_write_callback(self, cb):
        pass

    async def async_get_data(self):
        r = self._results.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def _coord(results):
    return coord_mod.RheemEziSETDataUpdateCoordinator(MagicMock(), _FakeApi(results), 5, MagicMock())


def test_one_failed_poll_keeps_last_data_and_stays_available():
    c = _coord([{"temp": 44}, HomeAssistantError("timeout")])
    asyncio.run(c.async_refresh())
    asyncio.run(c.async_refresh())
    assert c.last_update_success is True
    assert c.data == {"temp": 44}
    assert c.problem_flag is False


def test_two_failed_polls_mark_unavailable_and_recovery_clears():
    c = _coord([{"temp": 44}, HomeAssistantError("a"), HomeAssistantError("b"), {"temp": 45}])
    for _ in range(3):
        asyncio.run(c.async_refresh())
    assert c.last_update_success is False
    assert c.problem_flag is True
    asyncio.run(c.async_refresh())
    assert c.last_update_success is True
    assert c.problem_flag is False
    assert c.consecutive_poll_failures == 0


def test_first_poll_failure_without_data_is_unavailable():
    c = _coord([HomeAssistantError("startup")])
    asyncio.run(c.async_refresh())
    assert c.last_update_success is False
