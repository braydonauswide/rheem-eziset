"""Regression tests for 2.0.12: fast connect-timeout detection, fail-fast controls while
unreachable, response-based timeout-streak reset, quieter offline logs."""
from __future__ import annotations

import asyncio
import logging
import time
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import ServerTimeoutError

from conftest import HomeAssistantError, load

api_mod = load("api")
api_mod.DEBUG_AGENT_LOG = False

Api = api_mod.RheemEziSETApi


class _Resp:
    def __init__(self, status=200, body='{"mode": 5}'):
        self.status = status
        self._body = body

    async def text(self):
        return self._body

    async def json(self, content_type=None):
        import json

        return json.loads(self._body)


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
    api = Api(MagicMock(), "192.0.2.10", test_min_request_gap=0.0)
    seq = list(outcomes)
    session = MagicMock()
    session.get.side_effect = lambda url, timeout=None: _Ctx(seq.pop(0))
    api_mod.async_get_clientsession = MagicMock(return_value=session)
    return api


def _clear_waits(api):
    api._next_request_at = 0.0
    api._poll_backoff_until = 0.0
    api._connection_backoff_until = 0.0
    api._control_backoff_until = 0.0
    api._control_cooldown_until = 0.0


def _get(api, op_id="data-poll"):
    return asyncio.run(api._throttled_get_json("getInfo.cgi", op_id=op_id, control_seq_id="t"))


def _connect_timeout():
    # Exactly what aiohttp 3.8 raises for a connect-phase timeout (client.py).
    return ServerTimeoutError("Connection timeout to host http://192.0.2.10/getInfo.cgi")


def _read_timeout():
    return ServerTimeoutError("Timeout on reading data from socket")


# ---------------------------------------------------------------- N1
def test_request_timeout_has_sock_connect():
    assert Api.REQUEST_TIMEOUT.total == 25.0
    assert Api.REQUEST_TIMEOUT.sock_connect == 5.0


def test_connect_timeout_classification_old_aiohttp():
    assert Api._is_connect_timeout(_connect_timeout()) is True
    assert Api._is_connect_timeout(_read_timeout()) is False
    assert Api._is_connect_timeout(asyncio.TimeoutError()) is False, "bare total timeout is ambiguous"
    assert Api._is_connect_timeout(None) is False


def test_connect_timeout_classification_new_aiohttp(monkeypatch):
    class ConnectionTimeoutError(ServerTimeoutError):
        pass

    class SocketTimeoutError(ServerTimeoutError):
        pass

    monkeypatch.setattr(api_mod, "_AIOHTTP_CONNECTION_TIMEOUT_ERROR", ConnectionTimeoutError)
    monkeypatch.setattr(api_mod, "_AIOHTTP_SOCKET_TIMEOUT_ERROR", SocketTimeoutError)
    assert Api._is_connect_timeout(ConnectionTimeoutError("anything")) is True
    assert Api._is_connect_timeout(SocketTimeoutError("Connection timeout odd msg")) is False


def test_real_aiohttp_sock_connect_raises_connect_timeout_fast():
    """A hung TCP connect (SYN black-hole) on the installed aiohttp is classified as connect timeout."""

    async def run():
        loop = asyncio.get_running_loop()

        async def hang(*a, **k):
            await asyncio.sleep(30)

        loop.create_connection = hang  # instance attribute shadows the method
        async with aiohttp.ClientSession() as session:
            t0 = time.monotonic()
            with pytest.raises(asyncio.TimeoutError) as excinfo:
                async with session.get(
                    "http://192.0.2.10/getInfo.cgi",
                    timeout=aiohttp.ClientTimeout(total=25.0, sock_connect=0.3),
                ):
                    pass
            return excinfo.value, time.monotonic() - t0

    err, elapsed = asyncio.run(run())
    assert elapsed < 3.0, f"connect timeout should fire at sock_connect, took {elapsed:.1f}s"
    assert Api._is_connect_timeout(err) is True, f"{type(err).__name__}: {err}"


def test_first_connect_timeout_is_unreachable_no_lockout():
    api = _api([_connect_timeout()])
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._consecutive_timeouts == 1
    assert api._connection_failures == 1
    assert api._connection_backoff_until > time.monotonic()
    assert api._failure_count == 0, "connect timeout must not count toward the lockout"
    assert api._poll_failures == 0 and api._poll_backoff_until == 0.0
    assert api._lockout_until_monotonic is None


def test_first_read_timeout_keeps_lockout_path():
    api = _api([_read_timeout()])
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._failure_count == 1
    assert api._connection_failures == 0
    assert api._connection_backoff_until == 0.0


# ---------------------------------------------------------------- N2
@pytest.mark.parametrize("resp", [_Resp(status=500), _Resp(body="not json{")])
def test_any_http_response_resets_consecutive_timeouts(resp):
    api = _api([asyncio.TimeoutError(), resp, asyncio.TimeoutError()])
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._consecutive_timeouts == 1
    _clear_waits(api)
    with pytest.raises(HomeAssistantError):
        _get(api)  # 5xx / parse error: device answered
    assert api._consecutive_timeouts == 0
    _clear_waits(api)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert api._consecutive_timeouts == 1, "streak restarted, not 2 -> not treated as unreachable"
    assert api._connection_failures == 0


# ---------------------------------------------------------------- N4: control ops, unreachable branch
def test_control_op_timeout_in_unreachable_branch_leaves_control_state_untouched():
    api = _api([asyncio.TimeoutError()])
    api._consecutive_timeouts = 1  # second consecutive timeout -> unreachable
    api._record_failure = MagicMock(side_effect=AssertionError("_record_failure must not be called"))
    with pytest.raises(HomeAssistantError):
        _get(api, op_id="set_temp")
    assert api._control_failures == 0
    assert api._control_backoff_until == 0.0
    assert api._failure_count == 0
    assert api._connection_backoff_until > time.monotonic()


def test_control_op_connect_timeout_leaves_control_state_untouched():
    api = _api([_connect_timeout()])
    api._record_failure = MagicMock(side_effect=AssertionError("_record_failure must not be called"))
    with pytest.raises(HomeAssistantError):
        _get(api, op_id="bathfill_start")
    assert api._control_failures == 0
    assert api._control_backoff_until == 0.0
    assert api._control_cooldown_until == 0.0


# ---------------------------------------------------------------- N3: fail fast
def _unreachable_api():
    api = _api([])  # any HTTP call would IndexError -> proves no request was made
    api._connection_backoff_until = time.monotonic() + 15.0
    api._last_info = {"mode": 5, "flow": 0, "sTimeout": 0, "setTemp": 40, "tempMin": 37, "tempMax": 50,
                      "bathtempMin": 37, "bathtempMax": 45, "bathvolMin": 50, "bathvolMax": 300}
    return api


def test_set_temp_fails_fast_when_unreachable():
    api = _unreachable_api()
    wh = MagicMock()
    wh.min_temp, wh.max_temp = 37, 50
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api.async_set_temp(wh, 42))
    assert wh.rheem_target_temperature is None
    assert "set_temp" not in api._pending_writes


def test_bathfill_start_fails_fast_when_unreachable():
    api = _unreachable_api()
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api.async_start_bath_fill(40, 150))
    assert "bathfill_start" not in api._pending_writes
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api._do_start_bath_fill(temp=40, vol=150, origin="user", entity_id=None))


def test_session_timer_fails_fast_when_unreachable():
    api = _unreachable_api()
    number = MagicMock()
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api.async_set_session_timer(number, 300))
    assert number.rheem_session_timer is None
    assert "set_session_timer" not in api._pending_writes


def test_queued_executors_fail_fast_when_unreachable():
    api = _unreachable_api()
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api._do_set_temp(water_heater=None, temp=42, allow_bathfill_override=False,
                                     control_seq_id=None, origin="user", entity_id=None))
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api._do_set_session_timer(number=MagicMock(), session_timer=300))
    with pytest.raises(HomeAssistantError, match="unreachable"):
        asyncio.run(api._do_bathfill_set_temp(temp=40, vol=150, direction="up",
                                              requested_at=None, requested_ts_ms=None))


def test_cancel_and_restore_are_not_gated():
    api = _unreachable_api()
    asyncio.run(api.async_cancel_bath_fill(origin="user"))
    assert "bathfill_cancel" in api._pending_writes, "cancel must still be queued while unreachable"
    # system restore (allow_bathfill_override) bypasses the fail-fast gate
    asyncio.run(api.async_set_temp(None, 42, allow_bathfill_override=True, control_seq_id="bathfill_restore",
                                   origin="system"))
    assert "set_temp" in api._pending_writes


def test_controls_allowed_once_backoff_expired():
    api = _unreachable_api()
    api._connection_backoff_until = time.monotonic() - 1
    asyncio.run(api.async_start_bath_fill(40, 150))
    assert "bathfill_start" in api._pending_writes


# ---------------------------------------------------------------- LOG
def _levels(caplog):
    return [r.levelno for r in caplog.records if "HTTP/parse error" in r.getMessage()]


def test_offline_timeouts_log_per_request_line_below_error(caplog):
    api = _api([_connect_timeout()])
    caplog.set_level(logging.DEBUG)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert _levels(caplog) and all(lv < logging.ERROR for lv in _levels(caplog))


def test_real_http_errors_still_log_error(caplog):
    api = _api([_Resp(status=500)])
    caplog.set_level(logging.DEBUG)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert logging.ERROR in _levels(caplog)


def test_first_read_timeout_still_logs_error(caplog):
    api = _api([asyncio.TimeoutError()])
    caplog.set_level(logging.DEBUG)
    with pytest.raises(HomeAssistantError):
        _get(api)
    assert logging.ERROR in _levels(caplog)
