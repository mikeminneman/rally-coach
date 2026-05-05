from rally_coach.video.segment import make_segments


def test_segment_time_calculation():
    segments = make_segments(31, 15)
    assert len(segments) == 3
    assert segments[0].start_seconds == 0
    assert segments[1].start_seconds == 15
    assert segments[2].end_seconds == 31

