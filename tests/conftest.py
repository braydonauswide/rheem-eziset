"""Test harness: load rheem_eziset modules against lightweight Home Assistant stubs.

Home Assistant itself is not installed in the dev environment, so the HA modules the
integration imports are replaced with minimal stand-ins. Only the pieces whose
behaviour the tests rely on (HomeAssistantError, UpdateFailed, DataUpdateCoordinator's
refresh/last_update_success contract) are given real semantics.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

PKG_DIR = Path(__file__).resolve().parents[1] / "custom_components" / "rheem_eziset"


class _StubModule(types.ModuleType):
    def __getattr__(self, name):  # any unknown attribute becomes a permissive stub class
        if name.startswith("__"):
            raise AttributeError(name)
        stub = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, stub)
        return stub


def _stub(name: str) -> _StubModule:
    mod = sys.modules.get(name)
    if mod is None:
        mod = _StubModule(name)
        sys.modules[name] = mod
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(_stub(parent), child, mod)
    return mod


class HomeAssistantError(Exception):
    """Stand-in for homeassistant.exceptions.HomeAssistantError."""


class ConditionErrorMessage(HomeAssistantError):
    """Stand-in."""


class UpdateFailed(Exception):
    """Stand-in for homeassistant.helpers.update_coordinator.UpdateFailed."""


class DataUpdateCoordinator:
    """Minimal DataUpdateCoordinator with HA's refresh contract."""

    def __init__(self, hass=None, logger=None, name=None, update_interval=None, config_entry=None):
        self.hass = hass
        self.data = None
        self.last_update_success = True

    async def async_refresh(self):
        try:
            self.data = await self._async_update_data()
            self.last_update_success = True
        except UpdateFailed:
            self.last_update_success = False


for m in (
    "homeassistant",
    "homeassistant.const",
    "homeassistant.core",
    "homeassistant.config_entries",
    "homeassistant.exceptions",
    "homeassistant.components",
    "homeassistant.components.number",
    "homeassistant.components.water_heater",
    "homeassistant.helpers",
    "homeassistant.helpers.aiohttp_client",
    "homeassistant.helpers.storage",
    "homeassistant.helpers.update_coordinator",
):
    _stub(m)
sys.modules["homeassistant.const"].Platform = types.SimpleNamespace(
    SENSOR="sensor", BINARY_SENSOR="binary_sensor", SWITCH="switch", NUMBER="number",
    WATER_HEATER="water_heater", BUTTON="button", SELECT="select",
)
sys.modules["homeassistant.exceptions"].HomeAssistantError = HomeAssistantError
sys.modules["homeassistant.exceptions"].ConditionErrorMessage = ConditionErrorMessage
sys.modules["homeassistant.helpers.update_coordinator"].UpdateFailed = UpdateFailed
sys.modules["homeassistant.helpers.update_coordinator"].DataUpdateCoordinator = DataUpdateCoordinator
sys.modules["homeassistant.helpers.aiohttp_client"].async_get_clientsession = MagicMock()
sys.modules["homeassistant.helpers.storage"].Store = MagicMock()

# Load the integration as package "rheem_eziset" WITHOUT executing its __init__.py
# (which wires up HA platforms); submodules resolve via __path__.
pkg = types.ModuleType("rheem_eziset")
pkg.__path__ = [str(PKG_DIR)]
sys.modules["rheem_eziset"] = pkg


def load(name: str):
    full = f"rheem_eziset.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, PKG_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod
