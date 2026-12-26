"""Which of two notes was said first."""

from typing import NamedTuple


class Place(NamedTuple):
    """Where in time a note was said."""

    created_at: str
    session_id: str | None
    message_number: int  # messages are numbered as they are stored; 0 without a message
    start: int           # position in the message
    note_id: str

    @property
    def sort_key(self) -> tuple[str, int, int, str]:
        """Sort key, oldest first. Always decides, also where said_before() does not."""
        return self.created_at, self.message_number, self.start, self.note_id


def said_before(first: Place, second: Place) -> bool | None:
    """Whether one note was said before another, or None if nothing tells.

    Notes from one message share its time, so their order in it counts. So does
    the order of messages in one conversation.
    """
    if first.created_at != second.created_at:
        return first.created_at < second.created_at
    if (
        first.session_id is None or first.session_id != second.session_id
        or not first.message_number or not second.message_number
    ):
        return None
    a = first.message_number, first.start
    b = second.message_number, second.start
    return None if a == b else a < b
