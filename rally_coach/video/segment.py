from __future__ import annotations

import math

from rally_coach.models import Segment


def make_segments(duration_seconds: float, segment_seconds: float) -> list[Segment]:
    if duration_seconds <= 0:
        return []
    count = math.ceil(duration_seconds / segment_seconds)
    return [
        Segment(
            segment_index=i,
            start_seconds=i * segment_seconds,
            end_seconds=min(duration_seconds, (i + 1) * segment_seconds),
        )
        for i in range(count)
    ]

