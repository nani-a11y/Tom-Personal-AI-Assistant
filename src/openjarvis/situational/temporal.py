"""Temporal awareness module for Tom.

Provides system-clock anchored, timezone-aware datetime operations,
relative date calculations, deadline tracking, and situational prompt formatting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(slots=True)
class DateTimeInfo:
    """Structured timezone-aware datetime breakdown."""

    dt: datetime
    iso: str
    date_str: str
    time_str: str
    day_of_week: str
    is_weekend: bool
    timezone_name: str
    utc_offset: str
    formatted: str

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "iso": self.iso,
            "date": self.date_str,
            "time": self.time_str,
            "day_of_week": self.day_of_week,
            "is_weekend": self.is_weekend,
            "timezone": self.timezone_name,
            "utc_offset": self.utc_offset,
            "formatted": self.formatted,
        }


def _resolve_tz(tz: Optional[str | tzinfo]) -> tzinfo:
    """Resolve timezone argument or return local system timezone."""
    if tz is None:
        return datetime.now().astimezone().tzinfo or timezone.utc
    if isinstance(tz, str):
        try:
            return ZoneInfo(tz)
        except ZoneInfoNotFoundError:
            return datetime.now().astimezone().tzinfo or timezone.utc
    return tz


def get_current_time(tz: Optional[str | tzinfo] = None) -> DateTimeInfo:
    """Return the current system time with accurate timezone details.

    Never invents time; strictly uses the system clock.
    """
    target_tz = _resolve_tz(tz)
    now = datetime.now(target_tz)

    # Offset format: +05:30 or -04:00
    offset = now.strftime("%z")
    if len(offset) == 5:
        formatted_offset = f"UTC{offset[:3]}:{offset[3:]}"
    elif offset:
        formatted_offset = f"UTC{offset}"
    else:
        formatted_offset = "UTC"

    tz_name = now.tzname() or "UTC"
    day_name = now.strftime("%A")
    formatted = now.strftime(f"%A, %B %d, %Y %I:%M:%S %p {tz_name}")

    return DateTimeInfo(
        dt=now,
        iso=now.isoformat(),
        date_str=now.strftime("%Y-%m-%d"),
        time_str=now.strftime("%H:%M:%S"),
        day_of_week=day_name,
        is_weekend=now.weekday() >= 5,
        timezone_name=tz_name,
        utc_offset=formatted_offset,
        formatted=formatted,
    )


def get_relative_date(offset_days: int, tz: Optional[str | tzinfo] = None) -> DateTimeInfo:
    """Return DateTimeInfo offset by *offset_days* from now."""
    curr = get_current_time(tz)
    rel_dt = curr.dt + timedelta(days=offset_days)
    offset = rel_dt.strftime("%z")
    formatted_offset = f"UTC{offset[:3]}:{offset[3:]}" if len(offset) == 5 else f"UTC{offset}"
    tz_name = rel_dt.tzname() or "UTC"
    day_name = rel_dt.strftime("%A")

    return DateTimeInfo(
        dt=rel_dt,
        iso=rel_dt.isoformat(),
        date_str=rel_dt.strftime("%Y-%m-%d"),
        time_str=rel_dt.strftime("%H:%M:%S"),
        day_of_week=day_name,
        is_weekend=rel_dt.weekday() >= 5,
        timezone_name=tz_name,
        utc_offset=formatted_offset,
        formatted=rel_dt.strftime(f"%A, %B %d, %Y %I:%M:%S %p {tz_name}"),
    )


def parse_relative_date_query(query: str, base_dt: Optional[datetime] = None) -> Optional[datetime]:
    """Parse common relative date terms in user queries into target datetimes."""
    if not query:
        return None

    low = query.lower().strip()
    base = base_dt or datetime.now().astimezone()

    if "day after tomorrow" in low:
        return base + timedelta(days=2)
    if "tomorrow" in low:
        return base + timedelta(days=1)
    if "yesterday" in low:
        return base - timedelta(days=1)
    if "today" in low or "tonight" in low:
        return base
    if "next week" in low:
        return base + timedelta(days=7)

    # In X days / hours / minutes
    in_days = re.search(r"in\s+(\d+)\s+days?", low)
    if in_days:
        return base + timedelta(days=int(in_days.group(1)))

    in_hours = re.search(r"in\s+(\d+)\s+hours?", low)
    if in_hours:
        return base + timedelta(hours=int(in_hours.group(1)))

    in_mins = re.search(r"in\s+(\d+)\s+(?:mins?|minutes?)", low)
    if in_mins:
        return base + timedelta(minutes=int(in_mins.group(1)))

    # Day of week references (e.g. "this friday", "next monday")
    weekdays = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6,
    }
    for day_name, day_idx in weekdays.items():
        if day_name in low:
            days_ahead = (day_idx - base.weekday()) % 7
            if days_ahead == 0 and "next" in low:
                days_ahead = 7
            elif days_ahead == 0:
                days_ahead = 0
            elif "next" in low and days_ahead < 7:
                days_ahead += 7
            return base + timedelta(days=days_ahead)

    return None


def format_time_difference(target_dt: datetime, base_dt: Optional[datetime] = None) -> str:
    """Format the difference between target_dt and base_dt into human-friendly text."""
    base = base_dt or datetime.now(target_dt.tzinfo or timezone.utc)

    # Ensure both are timezone-aware or both naive
    if target_dt.tzinfo is not None and base.tzinfo is None:
        base = base.replace(tzinfo=target_dt.tzinfo)
    elif target_dt.tzinfo is None and base.tzinfo is not None:
        target_dt = target_dt.replace(tzinfo=base.tzinfo)

    diff = target_dt - base
    total_seconds = int(diff.total_seconds())
    is_past = total_seconds < 0
    secs = abs(total_seconds)

    days = secs // 86400
    hours = (secs % 86400) // 3600
    minutes = (secs % 3600) // 60

    if days > 0:
        rel = f"{days} day{'s' if days != 1 else ''}"
        if hours > 0:
            rel += f", {hours} hr{'s' if hours != 1 else ''}"
    elif hours > 0:
        rel = f"{hours} hour{'s' if hours != 1 else ''}"
        if minutes > 0:
            rel += f", {minutes} min{'s' if minutes != 1 else ''}"
    elif minutes > 0:
        rel = f"{minutes} minute{'s' if minutes != 1 else ''}"
    else:
        rel = "a few seconds"

    if is_past:
        return f"{rel} ago (overdue)"
    return f"in {rel}"


def get_temporal_context_summary() -> str:
    """Generate a compact, single-line temporal summary for prompt context."""
    now = get_current_time()
    tom = get_relative_date(1)
    yest = get_relative_date(-1)
    return (
        f"Current Time: {now.formatted} ({now.utc_offset}). "
        f"Today is {now.day_of_week}; Tomorrow is {tom.day_of_week} ({tom.date_str}); "
        f"Yesterday was {yest.day_of_week} ({yest.date_str})."
    )


__all__ = [
    "DateTimeInfo",
    "format_time_difference",
    "get_current_time",
    "get_relative_date",
    "get_temporal_context_summary",
    "parse_relative_date_query",
]
