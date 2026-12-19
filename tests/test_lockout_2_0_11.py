"""Regression tests for 2.0.11: consecutive getInfo timeouts mean 'unreachable', not 'overloaded'."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from aiohttp import ClientConnectorError
from aiohttp.client_reqrep import ConnectionKey

from conftest import HomeAssistantError, load

api_mod = load("api")
api_mod.DEBUG_AGENT_LOG = False  # keep the NDJSON debug log out of test runs


class _Resp:
    status = 200

    async def text(self):
        return '{"mode": 5}'

    async def json(self, content_type=None):
        return {"mode": 5}


class _Ctx:
    def __init__(self, outcome):
        self._outcome = outcome

    async def __aenter__(self):
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    async def __aexit__(self, *exc):
        return False


def _api(outcomes):
    """Api whose HTTP session yields `outcomes` in order (exception instance = raised on request)."""
    api = api_mod.RheemEziSETApi(MagicMock(), "192.0.2.10", test_min_request_gap=0.0)
    seq = list(outcomes)
    session = MagicMock()
    session.get.side_effect = lambda url, timeout=None: _Ctx(seq.pop(0))
    api_mod.async_get_clientsession = MagicMock(return_value=session)
    return api


def _clear_waits(api):
    """Drop rate-limit/backoff deadlines so the next call does not sleep (assert before calling)."""
    api._next_request_at = 0.0
    api._poll_backoff_until = 0.0
    api._connection_backoff_until = 0.0
    api._control_backoff_until = 0.0
    api._control_cooldown_until = 0.0


def _get(api, op_id="data-poll"):
    return asyncio.run(api._throttled_get_json("getInfo.cgi", op_id=op_id, control_seq_id="poll"))


def _connector_error() -> ClientConnectorError:
    key = ConnectionKey("192.0.2.10", 80, False, True, None, None, None)
    return ClientConnectorError(key, OSError(113, "No route to host"))


def test_single_timeout_keeps_lockout_path():
    api = _api([asyncio.TimeoutError()])
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._consecutive_timeouts == 1
    assert api._failure_count == 1, "a single timeout still counts toward the device lockout"
    assert api._poll_failures == 1 and api._poll_backoff_until > time.monotonic()
    assert api._connection_failures == 0
    assert api._connection_backoff_until == 0.0


def test_consecutive_timeouts_use_connection_backoff_not_lockout():
    api = _api([asyncio.TimeoutError() for _ in range(5)])
    with pytest.raises(HomeAssistantError):
        _get(api)
    for n in range(2, 6):
        _clear_waits(api)
        with pytest.raises(HomeAssistantError):
            _get(api)
        assert api._consecutive_timeouts == n
        assert api._connection_backoff_until > time.monotonic(), "unreachable timeouts apply connection backoff"
        assert api._connection_backoff_until - time.monotonic() <= 20.0 + 2.1
    assert api._failure_count == 1, "only the first timeout counts toward the lockout"
    assert api._lockout_level == 0
    assert api._lockout_until_monotonic is None
    assert api._connection_failures == 4


def test_success_resets_consecutive_timeouts():
    api = _api([asyncio.TimeoutError(), asyncio.TimeoutError(), _Resp(), asyncio.TimeoutError()])
    for _ in range(2):
        _clear_waits(api)
        with pytest.raises(HomeAssistantError):
            _get(api)
    assert api._consecutive_timeouts == 2
    _clear_waits(api)
    assert _get(api) == {"mode": 5}
    assert api._consecutive_timeouts == 0
    assert api._connection_failures == 0
    assert api._failure_count == 0
    # next lone timeout is back on the lockout path
    _clear_waits(api)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._consecutive_timeouts == 1
    assert api._failure_count == 1
    assert api._connection_backoff_until == 0.0


def test_connector_error_path_unchanged():
    api = _api([_connector_error(), _connector_error()])
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._connection_failures == 1
    assert api._failure_count == 0
    assert api._consecutive_timeouts == 0
    assert 0 < api._connection_backoff_until - time.monotonic() <= 5.0 + 0.6
    _clear_waits(api)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._connection_failures == 2
    assert api._failure_count == 0
    assert api._lockout_until_monotonic is None


def test_three_lone_timeouts_separated_by_success_never_hit_unreachable():
    api = _api([asyncio.TimeoutError(), _Resp()] * 3)
    for _ in range(6):
        _clear_waits(api)
        try:
            _get(api)
        except HomeAssistantError:
            pass
        assert api._connection_failures == 0


@pytest.mark.parametrize("start_level", [0, 1, 2, 3])
def test_health_check_timeout_does_not_escalate(start_level):
    api = _api([asyncio.TimeoutError()])
    api._lockout_level = start_level
    api._failure_count = 3
    api._lockout_until_monotonic = time.monotonic() - 1  # just expired
    api._health_check_pending = True

    async def via_throttled(path, **k):  # real HTTP path, no request queue
        return await api._throttled_get_json(path, **k)

    api._enqueue_request = via_throttled
    ok = asyncio.run(api._health_check_after_lockout())
    assert ok is False
    assert api._lockout_level == start_level, "timed-out probe must not escalate the lockout level"
    assert api._lockout_until_monotonic < time.monotonic(), "no new lockout armed"
    assert api._failure_count == 3, "timed-out probe is not recorded as a device failure"
    assert api._health_check_pending is True
    assert api._connection_backoff_until > time.monotonic()
    assert api._connection_failures == 1, "backoff applied once, not double counted"
