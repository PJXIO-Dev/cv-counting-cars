"""Tests for the counting logic. They need no model and no video: run `pytest`."""

from counter_modular import LineCounter, segment_intersection_test

FLAT = ((0, 100), (200, 100))


def drive(line, points, track_id=1):
    counter = LineCounter(line)
    for p in points:
        counter.update([(track_id, "car", p)])
    return counter


def test_center_landing_exactly_on_a_flat_line_is_counted():
    # the earlier version skipped this vehicle
    assert drive(FLAT, [(50, 99), (50, 100), (50, 101)]).total == 1


def test_slow_and_fast_vehicles_are_counted_in_both_directions():
    assert drive(FLAT, [(50, y) for y in range(80, 121)]).by_direction == {"in": 1}
    assert drive(FLAT, [(50, y) for y in range(120, 79, -1)]).by_direction == {"out": 1}
    assert drive(FLAT, [(50, 60), (50, 140)]).total == 1


def test_direction_does_not_depend_on_how_the_line_was_given():
    points = [(50, 90), (50, 110)]
    assert (
        drive(FLAT, points).by_direction
        == drive(FLAT[::-1], points).by_direction
        == {"in": 1}
    )


def test_vehicle_that_shakes_on_the_line_is_counted_once():
    assert drive(FLAT, [(50, y) for y in (98, 101, 99, 102, 100, 103)]).total == 1


def test_vehicle_that_stops_on_the_line_or_misses_it_is_not_counted():
    assert drive(FLAT, [(50, 98), (50, 100), (50, 100)]).total == 0
    assert drive(FLAT, [(250, 90), (250, 110)]).total == 0


def test_two_vehicles_in_the_same_frame():
    counter = LineCounter(FLAT)
    counter.update([(1, "car", (50, 95)), (2, "truck", (150, 105))])
    crossings = counter.update([(1, "car", (50, 105)), (2, "truck", (150, 95))])
    assert {(c.track_id, c.direction) for c in crossings} == {(1, "in"), (2, "out")}
    assert counter.by_label == {"car": 1, "truck": 1}


def test_vertical_and_tilted_lines():
    assert drive(((100, 0), (100, 200)), [(99, 50), (100, 50), (101, 50)]).total == 1
    assert segment_intersection_test((50, 0), (50, 100), (0, 0), (100, 100))
