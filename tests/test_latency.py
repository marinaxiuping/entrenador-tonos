"""Latencia de /api/analyze con el champion del registro (models/registry/, versionado; pesa 110 KB)."""

import io
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tonos.api import app, get_classifier
from tonos.inference import ToneClassifier
from tonos.registry import resolve_model_file

REGISTRY_DIR = Path(__file__).resolve().parents[1] / "models" / "registry"
# Practicar analiza al soltar el botón de grabar: por encima de un segundo la espera se nota.
MAX_MEDIAN_SECONDS = 1.0
TIMED_REQUESTS = 5
SAMPLE_RATE = 16_000


def rising_voice(duration_s: float = 0.6) -> bytes:
    """Vocal sintética con el F0 subiendo de 180 a 260 Hz (un tono 2), en WAV."""
    t = np.arange(int(duration_s * SAMPLE_RATE)) / SAMPLE_RATE
    f0 = np.linspace(180, 260, t.size)
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    samples = sum(np.sin(k * phase) / k for k in range(1, 8)) * 0.2
    buffer = io.BytesIO()
    sf.write(buffer, samples.astype(np.float32), SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client():
    model_file, _ = resolve_model_file(REGISTRY_DIR, "champion")
    classifier = ToneClassifier(model_file)
    app.dependency_overrides[get_classifier] = lambda: classifier
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_analyze_median_latency_is_bounded(client):
    upload = {"file": ("silaba.wav", rising_voice(), "audio/wav")}
    profile = {"reference_hz": "200", "fmin": "75", "fmax": "400"}
    # La primera petición paga la inicialización perezosa de torch y Praat.
    assert client.post("/api/analyze", files=upload, data=profile).status_code == 200
    durations = []
    for _ in range(TIMED_REQUESTS):
        start = time.perf_counter()
        response = client.post("/api/analyze", files=upload, data=profile)
        durations.append(time.perf_counter() - start)
        assert response.status_code == 200
    assert statistics.median(durations) < MAX_MEDIAN_SECONDS
