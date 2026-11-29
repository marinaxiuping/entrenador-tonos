"""Registra una versión del modelo de Practicar en models/registry/.

Dos modos:
  importar  registra un artefacto ya entrenado con las métricas que dejaron sus scripts
            (23 validación por hablante, 22 calibración). Se usó una vez para la v1, el modelo
            que la app servía desde el 2026-11-17, que queda como baseline y champion.
  entrenar  valida los datos, hace la validación por hablante, entrena con todos los hablantes
            y registra el resultado como challenger. Deja el informe y la matriz de confusión en
            outputs/registro/v<N>/.

En los dos casos, la versión guarda el hash de los datos de entrenamiento, que tiene que estar en
data/catalog.json (scripts/50), la firma del modelo y el baseline de monitorización.

Uso:
  uv run python scripts/51_registrar_modelo.py importar --artifact <modelo.pt>
  uv run python scripts/51_registrar_modelo.py entrenar --seed 1 --description "..."
"""

import argparse
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tonos.calibration import apply_temperature, probabilities_to_logits
from tonos.cnn import TrainingConfig
from tonos.data_checks import validate_training_contours
from tonos.data_version import file_sha256, find_by_hash, read_catalog
from tonos.evaluation import save_confusion
from tonos.monitoring import monitoring_baseline
from tonos.registry import register_version, signature_for
from tonos.training import TONES, cross_validate_by_speaker, train_artifact

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["importar", "entrenar"])
ap.add_argument("--contours", default="data/processed/contornos_toneperfect_praat.npz")
ap.add_argument("--catalog", default="data/catalog.json")
ap.add_argument("--registry", default="models/registry")
ap.add_argument("--description", default="")
# importar
ap.add_argument("--artifact", help="artefacto de scripts/25 (modo importar)")
ap.add_argument("--cv-dir", default="outputs/cnn_toneperfect/praat", help="metrics.json y oof_cnn.parquet de scripts/23")
ap.add_argument("--calibration", default="outputs/calibracion_toneperfect/praat/cnn/metrics.json")
# entrenar
ap.add_argument("--method", default="praat")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
ap.add_argument("--reports", default="outputs/registro")
args = ap.parse_args()

data_sha256 = file_sha256(args.contours)
catalog_name = find_by_hash(read_catalog(args.catalog), data_sha256)
if catalog_name is None:
    sys.exit(f"{args.contours} no está en {args.catalog}: catalógalo con scripts/50 antes de registrar")
data = np.load(args.contours, allow_pickle=True)
problems = validate_training_contours(data)
if problems:
    sys.exit(f"Datos de entrenamiento no válidos: {problems}")
data_reference = {"catalog": catalog_name, "sha256": data_sha256}
today = date.today().isoformat()


def import_existing_version() -> int:
    artifact = torch.load(args.artifact, map_location="cpu", weights_only=True)
    cv = json.loads((Path(args.cv_dir) / "metrics.json").read_text(encoding="utf-8"))
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    oof = pd.read_parquet(Path(args.cv_dir) / "oof_cnn.parquet")
    probabilities = apply_temperature(probabilities_to_logits(oof[[f"p{t}" for t in TONES]].to_numpy()),
                                      artifact["temperature"])
    by_speaker = {s: round(m["accuracy"], 4) for s, m in cv["por_hablante"].items()}
    metrics = {
        "accuracy_hablante_no_visto": round(cv["global"]["accuracy"], 4),
        "accuracy_peor_hablante": min(by_speaker.values()),
        "accuracy_por_hablante": by_speaker,
        "ece_calibrado": round(calibration["calibrado"]["ece"], 4),
        "temperatura": round(artifact["temperature"], 4),
    }
    return register_version(args.registry, args.artifact, {
        "description": args.description, "data": data_reference, "training": artifact["training"],
        "metrics": metrics, "signature": signature_for(artifact),
        "monitoring_baseline": monitoring_baseline(probabilities, TONES),
    }, today)


def train_new_version() -> int:
    config = TrainingConfig(epochs=args.epochs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    contours, tones, speakers = data["contours"], data["tone"].astype(int), data["speaker"]
    cv = cross_validate_by_speaker(contours, tones, speakers, config, device, args.seed)
    print(f"Validación por hablante: accuracy {cv.accuracy:.4f}, T={cv.temperature:.3f}")
    artifact = train_artifact(contours, tones, speakers, args.method, cv.temperature, config, device, args.seed)
    with tempfile.TemporaryDirectory() as scratch:
        artifact_file = Path(scratch) / "model.pt"
        torch.save(artifact, artifact_file)
        version = register_version(args.registry, artifact_file, {
            "description": args.description, "data": data_reference, "training": artifact["training"],
            "metrics": cv.metrics(), "signature": signature_for(artifact),
            "monitoring_baseline": monitoring_baseline(cv.probabilities, TONES),
        }, today)
    report_dir = Path(args.reports) / f"v{version}"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(cv.metrics(), indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    predicted = np.array(TONES)[cv.probabilities.argmax(axis=1)]
    save_confusion(tones, predicted, TONES, f"v{version}, hablante no visto", report_dir / "confusion.png")
    return version


version = import_existing_version() if args.mode == "importar" else train_new_version()
print(f"Registrada la versión {version} en {args.registry}")
