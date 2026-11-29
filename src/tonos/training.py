"""Receta de entrenamiento del modelo de Practicar: validación por hablante y artefacto final.

La usan scripts/25 (entrenar el artefacto) y scripts/51 (entrenar y registrar una versión),
y el smoke test del CI, para que el formato del artefacto y las métricas salgan de un solo sitio.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from tonos.calibration import (
    apply_temperature,
    calibrate_by_group,
    expected_calibration_error,
    fit_temperature,
)
from tonos.cnn import ContourCNN, TrainingConfig, contour_inputs, predict_logits, train_cnn

TONES = [1, 2, 3, 4]


@dataclass(frozen=True)
class CrossValidation:
    """Resultado de dejar fuera un hablante por fold. ``probabilities`` ya está calibrado."""

    accuracy: float
    accuracy_by_speaker: dict[str, float]
    temperature: float
    ece_calibrated: float
    probabilities: np.ndarray

    def metrics(self) -> dict:
        return {
            "accuracy_hablante_no_visto": round(self.accuracy, 4),
            "accuracy_peor_hablante": round(min(self.accuracy_by_speaker.values()), 4),
            "accuracy_por_hablante": {s: round(a, 4) for s, a in self.accuracy_by_speaker.items()},
            "ece_calibrado": round(self.ece_calibrated, 4),
            "temperatura": round(self.temperature, 4),
        }


def tone_labels(tones: np.ndarray) -> np.ndarray:
    return np.searchsorted(TONES, tones.astype(int))


def cross_validate_by_speaker(contours: np.ndarray, tones: np.ndarray, speakers: np.ndarray,
                              config: TrainingConfig, device: str, seed: int = 0) -> CrossValidation:
    """Entrena un modelo por hablante dejado fuera y calibra la temperatura out-of-fold.

    Las sílabas sin contorno no entrenan y se predicen con probabilidad uniforme, igual que en
    scripts/23, para que la accuracy cuente todas las sílabas.
    """
    x = contour_inputs(contours)
    labels = tone_labels(tones)
    has_contour = np.isfinite(x).all(axis=(1, 2))
    logits = np.zeros((len(x), len(TONES)))
    for speaker in np.unique(speakers):
        test = speakers == speaker
        model = train_cnn(x[~test & has_contour], labels[~test & has_contour], len(TONES), config, device, seed)
        predictable = test & has_contour
        logits[predictable] = predict_logits(model, x[predictable], device)
    temperature = fit_temperature(logits, labels)
    calibrated = calibrate_by_group(logits, labels, speakers)
    correct = logits.argmax(axis=1) == labels
    return CrossValidation(
        accuracy=float(correct.mean()),
        accuracy_by_speaker={str(s): float(correct[speakers == s].mean()) for s in np.unique(speakers)},
        temperature=temperature,
        ece_calibrated=expected_calibration_error(calibrated, labels),
        probabilities=apply_temperature(logits, temperature),
    )


def train_artifact(contours: np.ndarray, tones: np.ndarray, speakers: np.ndarray, f0_method: str,
                   temperature: float, config: TrainingConfig, device: str, seed: int = 0) -> dict:
    """Entrena con todos los hablantes y devuelve el artefacto que carga tonos.inference."""
    x = contour_inputs(contours)
    usable = np.isfinite(x).all(axis=(1, 2))
    model = train_cnn(x[usable], tone_labels(tones)[usable], len(TONES), config, device, seed)
    return build_artifact(model, contours, tones, speakers[usable], f0_method, temperature, config, seed)


def build_artifact(model: ContourCNN, contours: np.ndarray, tones: np.ndarray, training_speakers: np.ndarray,
                   f0_method: str, temperature: float, config: TrainingConfig, seed: int) -> dict:
    return {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "n_points": int(contours.shape[1]),
        "tones": TONES,
        "f0_method": f0_method,
        "temperature": float(temperature),
        "target_contours": {str(t): np.nanmean(contours[tones == t], axis=0).round(3).tolist() for t in TONES},
        "training": {**asdict(config), "seed": seed, "n_samples": int(len(training_speakers)),
                     "speakers": sorted(set(training_speakers.tolist()))},
    }
