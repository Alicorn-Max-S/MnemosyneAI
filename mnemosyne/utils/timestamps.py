"""Timestamps as the database stores them."""

from datetime import datetime, timezone


def to_timestamp(moment: str | datetime) -> str:
    """Return a moment in UTC, in the format of SQLite's column defaults.

    Stored timestamps are compared as text, so they must all look alike. A moment
    without an offset is taken as UTC.

    Raises:
        ValueError: If the text is not an ISO-8601 date and time.
    """
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    utc = moment.astimezone(timezone.utc)
    return f"{utc:%Y-%m-%dT%H:%M:%S}.{utc.microsecond // 1000:03d}Z"
