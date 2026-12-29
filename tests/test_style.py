"""The risk badge must never contradict the suggested action."""

import pytest

from app.style import risk_gauge, risk_level


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.0, "Low risk"), (0.332, "Low risk"), (0.334, "Medium risk"), (0.6, "High risk"), (1.0, "High risk")],
)
def test_risk_level_at_default_threshold(probability, expected):
    assert risk_level(probability, 1 / 3) == expected


def test_customer_below_a_high_threshold_is_low_risk():
    assert risk_level(0.65, 0.7) == "Low risk"


@pytest.mark.parametrize("threshold", [0.1, 1 / 3, 0.5, 0.75])
def test_gauge_bands_cover_the_dial_in_order(threshold):
    gauge = risk_gauge(0.24, threshold).data[0].gauge
    edges = [edge for step in gauge.steps for edge in step.range]
    assert edges[0] == 0 and edges[-1] == 100
    assert edges == sorted(edges)
