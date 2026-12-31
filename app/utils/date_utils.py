"""Which news day each puzzle uses."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


def today(timezone: str) -> date:
    return datetime.now(ZoneInfo(timezone)).date()


def to_local_date(timestamp: str, timezone: str) -> str:
    """ISO timestamp -> calendar date in the publication's own timezone."""
    moment = datetime.fromisoformat(timestamp)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ZoneInfo(timezone))
    return moment.astimezone(ZoneInfo(timezone)).date().isoformat()


def training_dates(submission: date, rounds: int, gap: int = 0, finals: int = 3) -> list[str]:
    """The days before the final-evaluation window, leaving out the `gap` nearest ones, oldest first."""
    last = submission - timedelta(days=finals + gap + 1)
    return [(last - timedelta(days=i)).isoformat() for i in range(rounds)][::-1]


def final_dates(submission: date, puzzles: int = 3) -> list[str]:
    """The days up to and including the day before submission, oldest first."""
    return [(submission - timedelta(days=i)).isoformat() for i in range(puzzles, 0, -1)]
