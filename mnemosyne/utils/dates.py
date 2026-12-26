"""Dates as people say them, and as notes store them.

An event is a partial ISO date, "2026", "2026-12" or "2026-12-28", with an
optional end of the same kind.
"""

import calendar
import logging
import os
import re
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mnemosyne.config import DEFAULT_TIMEZONE, TIMEZONE_ENV

logger = logging.getLogger(__name__)

_PARTIAL = re.compile(r"\d{4}(?:-\d{2}(?:-\d{2})?)?")
_WEEKDAY = re.compile(
    r"\b(?:(mon)|(tue)s?|(wed)(?:nes)?|(thu)r?s?|(fri)|(sat)(?:ur)?|(sun))(?:days?)?\b",
    re.IGNORECASE,
)


def local_time(timestamp: str, timezone_name: str | None = None) -> datetime:
    """Return a stored timestamp in a timezone, by default MNEMOSYNE_TIMEZONE or UTC.

    A name this system does not know is passed over.
    """
    moment = datetime.fromisoformat(timestamp)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    for name in (timezone_name, os.environ.get(TIMEZONE_ENV, "").strip(), DEFAULT_TIMEZONE):
        if name:
            try:
                return moment.astimezone(ZoneInfo(name))
            except (ValueError, OSError, ZoneInfoNotFoundError):
                logger.warning("Unknown timezone %r, using the next choice", name)
    return moment.astimezone(timezone.utc)


def today(timezone_name: str | None = None) -> date:
    """Return today's date, by default in MNEMOSYNE_TIMEZONE or UTC."""
    return local_time(datetime.now(timezone.utc).isoformat(), timezone_name).date()


def describe_day(day: date) -> str:
    """Return e.g. "Friday 25 December 2026"."""
    return f"{day:%A} {day.day} {day:%B %Y}"


def describe_moment(moment: datetime) -> str:
    """Return e.g. "Friday 25 December 2026, 14:05 (America/Los_Angeles)"."""
    return f"{describe_day(moment.date())}, {moment:%H:%M} ({moment.tzinfo})"


def _is_partial_date(value: object) -> bool:
    """Whether a value is a partial ISO date that exists."""
    if not isinstance(value, str) or not _PARTIAL.fullmatch(value):
        return False
    try:
        date.fromisoformat(value + "-01-01"[len(value) - 4:])
    except ValueError:
        return False
    return True


def event_problem(start: object, end: object, words: str) -> str | None:
    """Say why a date cannot be right for the words it was worked out from, or None."""
    if not _is_partial_date(start) or not (end is None or _is_partial_date(end)):
        return "not a date"
    if end is not None:
        common = min(len(start), len(end))
        if end[:common] < start[:common]:
            return "ends before it starts"
    # "until Monday" names the day it ends, "from Monday" the day it starts.
    named = {match.lastindex - 1 for match in _WEEKDAY.finditer(words)}
    days = {date.fromisoformat(day).weekday() for day in (start, end) if day and len(day) == 10}
    if named and days and not named & days:
        return "wrong weekday"
    return None


def last_day(value: str) -> date:
    """Return the last day of a partial ISO date: "2027-02" is over after 28 February."""
    year, month, day = (list(map(int, value.split("-"))) + [0, 0])[:3]
    month = month or 12
    return date(year, month, day or calendar.monthrange(year, month)[1])


def _in_words(value: str) -> str:
    """Return "28 December 2026", "December 2026" or "2026"."""
    year, *rest = value.split("-")
    if not rest:
        return year
    month = f"{calendar.month_name[int(rest[0])]} {year}"
    return f"{int(rest[1])} {month}" if len(rest) == 2 else month


def event_in_words(start: str, end: str | None) -> str:
    """Return an event's date the way a question would name it."""
    return _in_words(start) if end is None else f"{_in_words(start)} to {_in_words(end)}"
