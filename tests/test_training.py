"""Smoke test del entrenamiento: la receta completa con datos sintéticos y una época, en CPU.

Recorre validación por hablante, artefacto final, registro y carga en ToneClassifier, para que
un cambio en cualquiera de esos pasos rompa el CI y no el próximo reentrenamiento.
"""

import numpy as np
import torch

from tonos.cnn import TrainingConfig
from tonos.inference import ToneClassifier
from tonos.monitoring import monitoring_baseline
from tonos.registry import check_signature, register_version, resolve_model_file, signature_for
from tonos.training import TONES, cross_validate_by_speaker, train_artifact

N_POINTS = 64
SMOKE_CONFIG = TrainingConfig(epochs=1, batch_size=16)


def synthetic_contours(per_tone: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contornos con la forma de cada tono (llano, subida, valle, bajada) para dos hablantes."""
    t = np.linspace(0, 1, N_POINTS)
    shapes = {1: 0 * t + 3, 2: 4 * t - 2, 3: 8 * (t - 0.6) ** 2 - 3, 4: 3 - 6 * t}
    rng = np.random.default_rng(0)
    contours, tones, speakers = [], [], []
    for speaker in ["FV1", "MV1"]:
        for tone, shape in shapes.items():
            contours.append(shape + rng.normal(0, 0.3, (per_tone, N_POINTS)))
            tones += [tone] * per_tone
            speakers += [speaker] * per_tone
    return np.concatenate(contours), np.array(tones), np.array(speakers, dtype=object)


def test_training_recipe_produces_a_registrable_and_loadable_model(tmp_path):
    contours, tones, speakers = synthetic_contours()

    cv = cross_validate_by_speaker(contours, tones, speakers, SMOKE_CONFIG, "cpu")
    artifact = train_artifact(contours, tones, speakers, "praat", cv.temperature, SMOKE_CONFIG, "cpu")
    artifact_file = tmp_path / "model.pt"
    torch.save(artifact, artifact_file)
    registry_dir = tmp_path / "registry"
    register_version(registry_dir, artifact_file, {
        "metrics": cv.metrics(), "signature": signature_for(artifact),
        "monitoring_baseline": monitoring_baseline(cv.probabilities, TONES),
    }, "2026-11-29")

    model_file, entry = resolve_model_file(registry_dir, "champion")
    classifier = ToneClassifier(model_file)
    check_signature(entry["signature"], {"n_points": classifier.n_points, "tones": classifier.tones})
    assert set(cv.accuracy_by_speaker) == {"FV1", "MV1"}
    assert 0 <= cv.accuracy <= 1
    assert cv.probabilities.shape == (len(tones), len(TONES))
    assert np.allclose(cv.probabilities.sum(axis=1), 1)
    assert artifact["training"]["n_samples"] == len(tones)
