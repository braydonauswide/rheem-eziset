"""Constants for Rheem EziSET."""
from logging import Logger, getLogger

from homeassistant.const import Platform

LOGGER: Logger = getLogger(__package__)

# Component Data
NAME = "Rheem EziSET Water Heater"
IDPREFIX = "rheem_water_heater_"
DOMAIN = "rheem_eziset"
MANUFACTURER = "Rheem"
VERSION = "2.0.10"  # Note: Use manifest_version() from manifest.py for runtime version
PLATFORMS: list[Platform] = [
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
    Platform.NUMBER,
    Platform.WATER_HEATER,
    Platform.SWITCH,
]

# SCAN INTERVAL
CONF_SCAN_INTERVAL = "scan_interval"
DEFAULT_SCAN_INTERVAL = 2.5  # seconds (optimized from 3s - still safe, well above MIN_REQUEST_GAP 1.5s)

# Presets
PRESET_SLOTS = 6

# Default bath fill presets (used when the user has not configured any presets yet).
# These are intended to be HomeKit-friendly defaults that can be edited in Options.
DEFAULT_BATHFILL_PRESETS: dict[int, dict[str, object]] = {
    1: {"enabled": True, "name": "Children", "temp": 39, "vol": 110},
    2: {"enabled": True, "name": "Adults", "temp": 43, "vol": 140},
}

# Bath fill modes: 20 = waiting for tap, 25 = armed/heating, 30 = flowing, 35 = complete.
# Mode 15 is ordinary hot-tap use (conventional mode) and is NOT bath fill. Mode 20 is also the
# post-heat cooldown after mode 15, so it only counts as bath fill with bathfillCtrl==1 or an
# owned bath fill session (see RheemEziSETApi._is_bathfill_mode).
BATHFILL_MODES = (20, 25, 30, 35)
# Modes that are unambiguously bath fill on their own.
BATHFILL_ONLY_MODES = (25, 30, 35)
# Modes in which the heater is armed and waiting for the hot bath tap to be opened.
BATHFILL_WAITING_MODES = (20, 25)

# Options
CONF_BATHFILL_KEEPALIVE = "bathfill_keepalive"
DEFAULT_BATHFILL_KEEPALIVE = False

# Events
EVENT_BATHFILL_ARMED = "rheem_eziset_bathfill_armed"

# Mode Dictionary
CONST_MODE_MAP = {
    5: ("Idle", "mdi:water-boiler-auto"),
    10: ("Heating Control Mode", "mdi:thermometer"),
    15: ("Heating (Conventional Mode)", "mdi:fire"),
    20: ("Idle (Bath Fill Mode Waiting for Tap)", "mdi:bathtub-outline"),
    25: ("Heating (Bath Fill Mode)", "mdi:bathtub"),
    30: ("Heating (Bath Fill Mode - Flowing)", "mdi:bathtub"),
    35: ("Idle (Bath Fill Mode Complete)", "mdi:water-boiler-off"),
    99: ("Transient Exit Mode (Bath Fill Exit Sequence)", "mdi:progress-clock"),
}

# Status Dictionary
CONST_STATUS_MAP = {
    1: ("Idle", "mdi:water-boiler-auto"),
    2: ("Heating", "mdi:water-boiler"),
    3: ("Bath Fill Complete (Off)", "mdi:water-boiler-off"),
}

# Icon Dictionary
ICON_NAME = "mdi:label"
ICON_RAW = "mdi:raw"
ICON_TAPON = "mdi:water-pump"
ICON_TAPOFF = "mdi:water-pump-off"
ICON_TEMP = "mdi:thermometer"
ICON_TIMER = "mdi:timer"
ICON_WATERHEATER = "mdi:water-boiler"