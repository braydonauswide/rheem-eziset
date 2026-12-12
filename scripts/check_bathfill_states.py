#!/usr/bin/env python3
"""Standalone state-table check for bath fill mode classification and queue logic.

Runs WITHOUT Home Assistant, aiohttp or a device: HA/aiohttp imports are stubbed and every
device request goes to a fake transport that records the path. No request ever leaves the
process, so this is safe to run anywhere (it never sends ctrl.cgi / set.cgi to a heater).

Usage: python3 scripts/check_bathfill_states.py   (exit code 0 = all checks passed)
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PKG_DIR = REPO / "custom_components" / "rheem_eziset"


# ---------------------------------------------------------------------------
# Stubs for homeassistant + aiohttp (only what api.py / const.py import)
# ---------------------------------------------------------------------------
def _stub(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


class _HAError(Exception):
    pass


class _ConditionErrorMessage(_HAError):
    def __init__(self, type: str | None = None, message: str = "") -> None:  # noqa: A002
        super().__init__(message)
        self.type = type


class _Platform:
    SENSOR = "sensor"
    BINARY_SENSOR = "binary_sensor"
    NUMBER = "number"
    WATER_HEATER = "water_heater"
    SWITCH = "switch"


class _Store:
    def __init__(self, *args, **kwargs) -> None:
        self.data = None

    async def async_load(self):
        return self.data

    async def async_save(self, data) -> None:
        self.data = data


_stub("aiohttp", ClientError=Exception, ClientConnectorError=OSError, ClientTimeout=lambda **kw: kw)
_stub("homeassistant")
_stub("homeassistant.const", Platform=_Platform)
_stub("homeassistant.components")
_stub("homeassistant.components.number", NumberEntity=object)
_stub("homeassistant.components.water_heater", WaterHeaterEntity=object)
_stub("homeassistant.config_entries", ConfigEntry=object)
_stub("homeassistant.exceptions", ConditionErrorMessage=_ConditionErrorMessage, HomeAssistantError=_HAError)
_stub("homeassistant.helpers")
_stub("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda hass: None)
_stub("homeassistant.helpers.storage", Store=_Store)

# Load the integration modules as a package WITHOUT running its __init__.py (which needs full HA).
_pkg = types.ModuleType("rheem_eziset")
_pkg.__path__ = [str(PKG_DIR)]
sys.modules["rheem_eziset"] = _pkg
api_mod = importlib.import_module("rheem_eziset.api")
const_mod = importlib.import_module("rheem_eziset.const")


# ---------------------------------------------------------------------------
# Fake hass + fake device transport
# ---------------------------------------------------------------------------
class _Bus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def async_fire(self, event_type: str, data: dict) -> None:
        self.events.append((event_type, data))


class _Hass:
    def __init__(self) -> None:
        self.bus = _Bus()
        self.states = types.SimpleNamespace(get=lambda _eid: None)

    def async_create_task(self, coro):
        coro.close()  # debug-log reset; not needed here

    async def async_add_executor_job(self, func, *args):
        return func(*args)


def make_api(info: dict | None = None, responses: dict | None = None):
    """Build an api with a fake transport. responses maps path prefix -> dict or list of dicts."""
    api = api_mod.RheemEziSETApi(_Hass(), "192.0.2.1")
    api._schedule_drain = lambda: None  # never auto-execute queued ops in checks
    api.sent: list[str] = []
    queue = {k: (list(v) if isinstance(v, list) else v) for k, v in (responses or {}).items()}

    async def fake_request(path: str, *args, **kwargs):
        api.sent.append(path)
        for prefix in sorted(queue, key=len, reverse=True):
            if path.startswith(prefix):
                val = queue[prefix]
                if isinstance(val, list):
                    return dict(val.pop(0) if len(val) > 1 else val[0])
                return dict(val)
        return {}

    api._enqueue_request = fake_request
    if info is not None:
        api._last_info = dict(info)
    return api


IDLE = {"mode": 5, "state": 1, "flow": 0, "sTimeout": 0, "sid": 0, "temp": 50, "sessionTimer": 600,
        "bathtempMin": 30, "bathtempMax": 50, "bathvolMin": 10, "bathvolMax": 200, "tempMin": 37, "tempMax": 50}
TAP_IN_USE = {**IDLE, "mode": 15, "state": 2, "flow": 8.5}
COOLDOWN_20 = {**IDLE, "mode": 20, "state": 1, "flow": 0}
ARMED_20 = {**IDLE, "mode": 20, "bathfillCtrl": 1, "sid": 1493, "sTimeout": 590, "reqbathtemp": 39, "reqbathvol": 110}
ARMED_25 = {**ARMED_20, "mode": 25}
FILLING_30 = {**ARMED_20, "mode": 30, "flow": 12.0, "fillPercent": 20.0}
COMPLETE_35 = {**ARMED_20, "mode": 35, "state": 3, "flow": 0, "fillPercent": 100.0}
EXIT_99 = {**IDLE, "mode": 99, "appErrCode": 8}
STATE3_IDLE = {**IDLE, "state": 3}

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: object = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if not cond and detail != "" else ""))
    if not cond:
        FAILURES.append(name)


def no_device_writes(api) -> bool:
    return not any(p.startswith(("ctrl.cgi", "set.cgi", "clearAppError")) for p in api.sent)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_classification() -> None:
    api = make_api()
    table = [
        ("mode 5 idle", IDLE, False),
        ("mode 15 tap use", TAP_IN_USE, False),
        ("mode 20 cooldown (no ctrl, no session)", COOLDOWN_20, False),
        ("mode 20 with bathfillCtrl=1", ARMED_20, True),
        ("mode 25", ARMED_25, True),
        ("mode 30", FILLING_30, True),
        ("mode 35", COMPLETE_35, True),
        ("mode 99 (exit transient, no ctrl)", EXIT_99, False),
        ("state 3 at mode 5", STATE3_IDLE, False),
    ]
    for name, data, expected in table:
        check(f"classify: {name} -> bathfill_active={expected}", api._bathfill_active(data) is expected,
              api._bathfill_active(data))
    check("const: 15 not in BATHFILL_MODES", 15 not in const_mod.BATHFILL_MODES)
    latched = make_api()
    latched._bathfill_latched = True
    check("classify: mode 20 counts while our bath fill session is latched", latched._is_bathfill_mode(COOLDOWN_20))
    check("phase: mode 15 tap use (switch off) is idle, not filling", api.bathfill_phase(TAP_IN_USE)[0] == "idle",
          api.bathfill_phase(TAP_IN_USE))
    check("engaged: mode 15 tap use not engaged", not api._bathfill_engaged(TAP_IN_USE))
    check("phase: mode 25 flow 0 ctrl 1 -> waiting_for_tap with seconds",
          api.bathfill_phase(ARMED_25) == ("waiting_for_tap", 590), api.bathfill_phase(ARMED_25))
    check("phase: mode 30 flowing -> filling", api.bathfill_phase(FILLING_30)[0] == "filling")
    check("phase: mode 35 -> complete", api.bathfill_phase(COMPLETE_35)[0] == "complete")


def check_op_ready() -> None:
    api = make_api()
    start = {"temp": 39, "vol": 110, "origin": "user", "entity_id": None}
    ready, reason, drop = api._op_ready("bathfill_start", start, TAP_IN_USE)
    check("(a) start during mode 15 waits (flow_active) and is kept, not dropped",
          (ready, reason, drop) == (False, "flow_active", False), (ready, reason, drop))
    ready, reason, drop = api._op_ready("bathfill_start", start, COOLDOWN_20)
    check("start during mode 20 cooldown waits (kept)", ready is False and drop is False, (ready, reason, drop))
    ready, reason, drop = api._op_ready("bathfill_start", start, ARMED_25)
    check("start while already armed is dropped as already_active", (reason, drop) == ("bathfill_already_active", True),
          (ready, reason, drop))
    ready, reason, drop = api._op_ready("bathfill_start", start, IDLE)
    check("start at idle is ready", ready is True, (ready, reason, drop))


async def check_set_temp_routing() -> None:
    api = make_api(TAP_IN_USE)
    await api.async_set_temp(None, 45)
    check("(b) set_temp during mode 15 enqueues set_temp, not bathfill_set_temp",
          "set_temp" in api._pending_writes and "bathfill_set_temp" not in api._pending_writes,
          list(api._pending_writes))
    api = make_api(ARMED_25)
    await api.async_set_temp(None, 41)
    check("set_temp during armed bath fill routes to bathfill_set_temp", "bathfill_set_temp" in api._pending_writes,
          list(api._pending_writes))


async def check_exit_confirmation() -> None:
    for name, state in (("20(ctrl)", ARMED_20), ("25", ARMED_25), ("30", {**FILLING_30, "flow": 0}), ("35", COMPLETE_35)):
        still_active = {k: v for k, v in state.items() if k != "bathfillCtrl"}  # inconclusive confirmation
        api = make_api(state, {
            "getInfo.cgi?sid=": still_active,
            "getInfo.cgi": state,
            "ctrl.cgi": {"sid": 1493},
        })
        api._owned_sid = 1493
        api._bathfill_latched = True
        api._bathfill_accepted = True
        raised = False
        try:
            await api._do_cancel_bath_fill(origin="user", entity_id=None)
        except _ConditionErrorMessage:
            raised = True
        check(f"(c) exit confirmation retries when device still in bath fill mode {name}", raised, api.sent)


async def check_latch_clear() -> None:
    api = make_api(COMPLETE_35, {"getInfo.cgi": IDLE, "getParams.cgi": {}, "version.cgi": {}})
    api._bathfill_latched = True
    api._completion_latched = True
    api._ignore_completion_state = True
    await api.async_get_data()
    check("(d) latches clear after completion back to mode 5",
          not api._bathfill_latched and not api._completion_latched and not api._bathfill_accepted,
          (api._bathfill_latched, api._completion_latched, api._bathfill_accepted))
    check("(d) latch-clear poll sent no device writes", no_device_writes(api), api.sent)


async def check_armed_event_and_keepalive_default() -> None:
    api = make_api(ARMED_25, {"getInfo.cgi": ARMED_25, "getParams.cgi": {}, "version.cgi": {}})
    api._owned_sid = 1493
    api._bathfill_accepted = True
    api._bathfill_latched = True
    api._bathfill_target_temp, api._bathfill_target_vol = 39, 110
    await api.async_get_data()
    await api.async_get_data()
    events = [e for e in api.hass.bus.events if e[0] == const_mod.EVENT_BATHFILL_ARMED]
    check("armed event fires exactly once per accepted session", len(events) == 1, events)
    check("armed event carries temp/vol/seconds_remaining",
          bool(events) and events[0][1].get("temp") == 39 and events[0][1].get("vol") == 110
          and events[0][1].get("seconds_remaining") == 590, events)

    low = {**ARMED_25, "sTimeout": 60}
    api = make_api(low, {"getInfo.cgi": low, "getParams.cgi": {}, "version.cgi": {}})
    api._owned_sid, api._bathfill_accepted, api._bathfill_target_vol = 1493, True, 110
    await api.async_get_data()
    check("keep-alive is OFF by default (no set.cgi even at sTimeout 60)", no_device_writes(api), api.sent)

    api = make_api(low, {"getInfo.cgi": low, "getParams.cgi": {}, "version.cgi": {}, "set.cgi": {"sTimeout": 600}})
    api._owned_sid, api._bathfill_accepted, api._bathfill_target_vol = 1493, True, 110
    api.bathfill_keepalive_enabled = True
    for _ in range(4):
        await api.async_get_data()
    sets = [p for p in api.sent if p.startswith("set.cgi")]
    check("keep-alive (opt-in, fake transport) capped at 2 per session",
          sets == ["set.cgi?sid=1493&setBathVol=110"] * 2, sets)
    filling = {**FILLING_30, "sTimeout": 60}
    api = make_api(filling, {"getInfo.cgi": filling, "getParams.cgi": {}, "version.cgi": {}})
    api._owned_sid, api._bathfill_accepted, api._bathfill_target_vol = 1493, True, 110
    api.bathfill_keepalive_enabled = True
    await api.async_get_data()
    check("keep-alive never sent while water is flowing", no_device_writes(api), api.sent)


async def check_coalescing() -> None:
    api = make_api(ARMED_25)
    await api.async_cancel_bath_fill(origin="user")
    await api.async_start_bath_fill(39, 110, origin="user")
    check("off->on at mode 25, same profile: pending cancel dropped, nothing queued",
          not api._pending_writes, list(api._pending_writes))
    check("off->on at mode 25 sent nothing to the device", not api.sent, api.sent)

    api = make_api(COMPLETE_35)
    await api.async_cancel_bath_fill(origin="user")
    await api.async_start_bath_fill(39, 110, origin="user")
    check("off->on at mode 35: exit still queued before the new start",
          list(api._pending_writes) == ["bathfill_cancel", "bathfill_start"], list(api._pending_writes))

    api = make_api(ARMED_25)
    await api.async_cancel_bath_fill(origin="user")
    await api.async_start_bath_fill(43, 140, origin="user")
    check("off->on at mode 25 with a different profile: cancel then start",
          list(api._pending_writes) == ["bathfill_cancel", "bathfill_start"], list(api._pending_writes))

    api = make_api(ARMED_25)
    await api.async_cancel_bath_fill(origin="user")
    api._executing_op = "bathfill_cancel"
    await api.async_start_bath_fill(39, 110, origin="user")
    check("cancel already executing is never coalesced", "bathfill_start" in api._pending_writes,
          list(api._pending_writes))


async def main() -> int:
    check_classification()
    check_op_ready()
    await check_set_temp_routing()
    await check_exit_confirmation()
    await check_latch_clear()
    await check_armed_event_and_keepalive_default()
    await check_coalescing()
    check("agent debug log is off by default", api_mod.DEBUG_AGENT_LOG is False)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED")
        return 1
    print("All bath fill state checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
