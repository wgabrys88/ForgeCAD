import json
import math

from forgecad.draw.occlusion import visible_segments
from forgecad.model import load_build

from paths import BUILD, GOLDEN, PART


def test_golden_segments_match_within_half_a_tenth():
    before = GOLDEN.read_bytes()
    golden = json.loads(before)
    build = load_build(BUILD, default_part=PART)
    engine = [
        (segment.start, segment.end, segment.state)
        for segment in visible_segments(build)
        if segment.state in ("visible", "hidden")
    ]
    golden_segments = [
        (tuple(item["from"]), tuple(item["to"]), item["state"]) for item in golden["segments"]
    ]
    endpoints = []
    for start, end, _state in golden_segments:
        endpoints.append(start)
        endpoints.append(end)

    golden_failures = _failures(golden_segments, engine, endpoints)
    engine_failures = _failures(engine, golden_segments, endpoints)
    assert golden_failures == []
    assert engine_failures == []
    assert GOLDEN.read_bytes() == before


def _failures(source, target, endpoints):
    failures = []
    for start, end, state in source:
        for point in _samples(start, end):
            if _near_endpoint(point, endpoints):
                continue
            if not _hits(point, state, target):
                failures.append((point, state))
                if len(failures) >= 8:
                    return failures
    return failures


def _samples(start, end):
    length = _dist(start, end)
    points = [start]
    if length == 0:
        return points
    steps = int(math.floor(length + 1e-9))
    for index in range(1, steps + 1):
        t = index / length
        if t < 1.0 - 1e-12:
            points.append(_lerp(start, end, t))
    if _dist(points[-1], end) > 1e-6:
        points.append(end)
    return points


def _near_endpoint(point, endpoints) -> bool:
    return any(_dist(point, endpoint) <= 5.0 for endpoint in endpoints)


def _hits(point, state, segments) -> bool:
    for start, end, seg_state in segments:
        if seg_state != state:
            continue
        if _point_segment(point, start, end) <= 0.05:
            return True
    return False


def _point_segment(point, start, end) -> float:
    ax, ay, az = start
    bx, by, bz = end
    ab = (bx - ax, by - ay, bz - az)
    length2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2
    if length2 <= 1e-18:
        return _dist(point, start)
    t = ((point[0] - ax) * ab[0] + (point[1] - ay) * ab[1] + (point[2] - az) * ab[2]) / length2
    t = max(0.0, min(1.0, t))
    return _dist(point, (ax + ab[0] * t, ay + ab[1] * t, az + ab[2] * t))


def _lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _dist(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
