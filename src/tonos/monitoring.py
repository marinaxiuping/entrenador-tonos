"""Monitorización de la inferencia a partir de los logs JSON de la API.

Agrega los eventos ``prediccion`` (volumen, tonos predichos, confianza) y mide el drift frente
al baseline de la versión en producción, calculado con las predicciones out-of-fold de Tone Perfect
al registrarla. Si el drift supera el umbral, lo registra como alerta y sale con código 1, para
que el CronJob de Kubernetes quede marcado como fallido.

El drift de confianza es la señal útil: la caída conocida del modelo (0,566 de accuracy en habla
continua) viene de audio fuera de dominio, que baja la confianza. La distribución de tonos
predichos depende también de qué sílabas elige practicar cada usuario, así que su alerta es solo
orientativa.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tonos.logging_config import configure_logging
from tonos.registry import alias_entry, load_registry

PREDICTION_EVENT = "prediccion"
CONFIDENCE_BINS = [0.25, 0.5, 0.7, 0.9, 0.99, 1.0]
# Regla habitual del PSI: por encima de 0,25 la distribución ha cambiado de forma importante.
PSI_ALERT_THRESHOLD = 0.25
# Con menos predicciones el PSI es sobre todo ruido de muestreo.
MIN_EVENTS_FOR_DRIFT = 100
PSI_EPSILON = 1e-4


@dataclass(frozen=True)
class DriftReport:
    n_events: int
    psi_confidence: float | None
    psi_tones: float | None
    alerts: list[str]

    @property
    def has_alert(self) -> bool:
        return bool(self.alerts)


def confidence_histogram(confidences: Iterable[float]) -> list[float]:
    """Proporción de predicciones en cada tramo de CONFIDENCE_BINS."""
    values = np.asarray(list(confidences), dtype=float)
    counts, _ = np.histogram(values, bins=CONFIDENCE_BINS)
    return (counts / max(len(values), 1)).round(6).tolist()


def tone_distribution(tones: Iterable[int], classes: list[int]) -> list[float]:
    counts = Counter(tones)
    total = max(sum(counts.values()), 1)
    return [round(counts[tone] / total, 6) for tone in classes]


def monitoring_baseline(probabilities: np.ndarray, classes: list[int]) -> dict:
    """Baseline de una versión: sus predicciones out-of-fold, ya calibradas."""
    predicted = [classes[i] for i in probabilities.argmax(axis=1)]
    return {
        "confidence_bins": CONFIDENCE_BINS,
        "confidence_histogram": confidence_histogram(probabilities.max(axis=1)),
        "tone_classes": classes,
        "tone_distribution": tone_distribution(predicted, classes),
        "mean_confidence": round(float(probabilities.max(axis=1).mean()), 4),
    }


def population_stability_index(expected: list[float], observed: list[float]) -> float:
    expected_share = np.clip(np.asarray(expected, dtype=float), PSI_EPSILON, None)
    observed_share = np.clip(np.asarray(observed, dtype=float), PSI_EPSILON, None)
    return float(np.sum((observed_share - expected_share) * np.log(observed_share / expected_share)))


def read_prediction_events(lines: Iterable[str]) -> Iterator[dict]:
    """Eventos de predicción de un log JSONL. Las líneas que no son JSON (p. ej. de uvicorn) se saltan."""
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("message") == PREDICTION_EVENT:
            yield event


def summarize_predictions(events: Iterable[dict], classes: list[int]) -> dict:
    """Métricas derivadas de los logs, en una sola pasada."""
    per_day: Counter[str] = Counter()
    tones, confidences, latencies, correct = [], [], [], []
    for event in events:
        per_day[event["ts"][:10]] += 1
        tones.append(event["tone"])
        confidences.append(event["confidence"])
        latencies.append(event["latency_ms"])
        if event.get("correct") is not None:
            correct.append(event["correct"])
    return {
        "n_events": len(tones),
        "events_per_day": dict(sorted(per_day.items())),
        "tone_distribution": tone_distribution(tones, classes),
        "confidence_histogram": confidence_histogram(confidences),
        "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else None,
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "target_tone_hit_rate": round(float(np.mean(correct)), 4) if correct else None,
    }


def evaluate_drift(summary: dict, baseline: dict, threshold: float = PSI_ALERT_THRESHOLD,
                   min_events: int = MIN_EVENTS_FOR_DRIFT) -> DriftReport:
    if summary["n_events"] < min_events:
        return DriftReport(summary["n_events"], None, None, [])
    psi_confidence = population_stability_index(baseline["confidence_histogram"], summary["confidence_histogram"])
    psi_tones = population_stability_index(baseline["tone_distribution"], summary["tone_distribution"])
    alerts = [f"drift de {name}: PSI {psi:.3f} > {threshold}"
              for name, psi in [("confianza", psi_confidence), ("tonos predichos", psi_tones)] if psi > threshold]
    return DriftReport(summary["n_events"], round(psi_confidence, 4), round(psi_tones, 4), alerts)


def main() -> None:
    """Entry point ``tonos-monitor``: informe de los logs de inferencia; sale con 1 si hay alerta."""
    parser = argparse.ArgumentParser(description="Métricas y drift de la inferencia a partir de los logs")
    parser.add_argument("--log-file", default=os.environ.get("TONOS_LOG_FILE"))
    parser.add_argument("--registry", default=os.environ.get("TONOS_MODEL_REGISTRY", "models/registry"))
    parser.add_argument("--alias", default=os.environ.get("TONOS_MODEL_ALIAS", "champion"))
    parser.add_argument("--report", default=os.environ.get("TONOS_MONITOR_REPORT"),
                        help="fichero JSON donde guardar el informe (opcional)")
    args = parser.parse_args()
    logger = configure_logging(os.environ.get("TONOS_LOG_LEVEL", "INFO"))
    if not args.log_file or not Path(args.log_file).exists():
        logger.error("no hay log de inferencia", extra={"fields": {"log_file": args.log_file}})
        sys.exit(2)

    version = alias_entry(load_registry(args.registry), args.alias)
    baseline = version["monitoring_baseline"]
    with open(args.log_file, encoding="utf-8") as log:
        summary = summarize_predictions(read_prediction_events(log), baseline["tone_classes"])
    drift = evaluate_drift(summary, baseline)
    report = {"model_version": version["version"], **summary, "drift": asdict(drift)}
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for alert in drift.alerts:
        logger.warning("alerta_drift", extra={"fields": {"detalle": alert, "model_version": version["version"]}})
    logger.info("informe_monitorizacion", extra={"fields": report})
    sys.exit(1 if drift.has_alert else 0)
