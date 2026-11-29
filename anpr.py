"""Pluggable licence-plate layer for SpotWatch.

The app does not depend on one ANPR vendor. Any engine (Plate Recognizer Stream,
a local model, a manual operator) can supply a plate by calling
``POST /api/device/plate`` with the device token. High-confidence plates are
accepted automatically; low-confidence or unreadable plates go to the patrol
board for employee confirmation.

A local engine can also be wired in by registering a reader:

    import anpr
    anpr.register(MyReader())       # MyReader.read(frame) -> (plate, confidence, vehicle)
"""
from __future__ import annotations

import os
import re

MIN_CONF = float(os.getenv("PLATE_MIN_CONF", "0.80"))


class PlateReader:
    """Base class for an on-machine ANPR engine."""

    name = "none"

    def read(self, frame):
        """Return (plate, confidence, vehicle_type) or None."""
        return None


_reader = PlateReader()


def register(reader: PlateReader):
    global _reader
    _reader = reader
    return _reader


def reader():
    return _reader


def normalize_plate(text) -> str:
    """Keep letters, digits and Arabic characters; drop spaces, dashes, dots."""
    raw = str(text or "").upper()
    return re.sub(r"[^A-Z0-9\u0600-\u06FF]", "", raw)[:16]


def decision(confidence, plate) -> str:
    """accepted -> use automatically; review -> employee checks it."""
    if not plate:
        return "no_plate"
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        conf = 0.0
    return "accepted" if conf >= MIN_CONF else "review"
