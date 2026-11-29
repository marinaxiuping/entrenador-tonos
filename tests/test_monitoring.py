"""Logs JSON, métricas derivadas y alerta de drift."""

import json
import logging

import numpy as np
import pytest

from tonos.logging_config import JsonFormatter
from tonos.monitoring import (
    MIN_EVENTS_FOR_DRIFT,
    PSI_ALERT_THRESHOLD,
    evaluate_drift,
    monitoring_baseline,
    population_stability_index,
    read_prediction_events,
    summarize_predictions,
)

TONES = [1, 2, 3, 4]


def prediction_line(tone: int, confidence: float, day: str = "2026-11-29") -> str:
    return json.dumps({"ts": f"{day}T10:00:00.000+00:00", "level": "INFO", "message": "prediccion",
                       "tone": tone, "confidence": confidence, "latency_ms": 12.0, "correct": tone == 2})


@pytest.fixture
def baseline():
    # Como el de Tone Perfect: tonos equilibrados y casi todo con confianza > 0,99.
    probabilities = np.full((400, 4), 0.001)
    probabilities[np.arange(400), np.arange(400) % 4] = 0.997
    return monitoring_baseline(probabilities, TONES)


def summary_of(lines: list[str]) -> dict:
    return summarize_predictions(read_prediction_events(lines), TONES)


class TestJsonFormatter:
    def test_writes_one_json_object_with_the_event_fields(self):
        record = logging.LogRecord("tonos.api", logging.INFO, __file__, 1, "prediccion", None, None)
        record.fields = {"tone": 3, "confidence": 0.9}

        payload = json.loads(JsonFormatter().format(record))

        assert payload["level"] == "INFO"
        assert payload["message"] == "prediccion"
        assert payload["tone"] == 3
        assert "ts" in payload


class TestSummarizePredictions:
    def test_skips_lines_that_are_not_prediction_events(self):
        lines = [prediction_line(1, 0.99), "INFO: uvicorn arrancado", json.dumps({"message": "sin_voz"})]

        assert summary_of(lines)["n_events"] == 1

    def test_derives_volume_distribution_and_hit_rate(self):
        lines = [prediction_line(2, 0.99, "2026-11-28"), prediction_line(2, 0.95), prediction_line(4, 0.6)]

        summary = summary_of(lines)

        assert summary["events_per_day"] == {"2026-11-28": 1, "2026-11-29": 2}
        assert summary["tone_distribution"] == pytest.approx([0, 2 / 3, 0, 1 / 3], abs=1e-6)
        assert summary["target_tone_hit_rate"] == pytest.approx(2 / 3, abs=1e-4)


class TestDrift:
    def test_psi_is_zero_for_identical_distributions(self):
        assert population_stability_index([0.25] * 4, [0.25] * 4) == pytest.approx(0)

    def test_no_alert_when_traffic_looks_like_the_baseline(self, baseline):
        lines = [prediction_line(i % 4 + 1, 0.997) for i in range(MIN_EVENTS_FOR_DRIFT)]

        report = evaluate_drift(summary_of(lines), baseline)

        assert not report.has_alert
        assert report.psi_confidence < PSI_ALERT_THRESHOLD

    def test_alerts_when_confidence_drops(self, baseline):
        lines = [prediction_line(i % 4 + 1, 0.6) for i in range(MIN_EVENTS_FOR_DRIFT)]

        report = evaluate_drift(summary_of(lines), baseline)

        assert report.has_alert
        assert report.psi_confidence > PSI_ALERT_THRESHOLD
        assert "confianza" in report.alerts[0]

    def test_does_not_evaluate_with_too_few_events(self, baseline):
        lines = [prediction_line(1, 0.6) for _ in range(MIN_EVENTS_FOR_DRIFT - 1)]

        report = evaluate_drift(summary_of(lines), baseline)

        assert report.psi_confidence is None
        assert not report.has_alert
