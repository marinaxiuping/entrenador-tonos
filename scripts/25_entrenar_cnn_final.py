"""Entrena la CNN de producción con todos los hablantes de Tone Perfect y la empaqueta.

El artefacto incluye todo lo que necesita la inferencia: pesos, configuración del F0,
temperatura de calibración y el contorno objetivo de cada tono (media del corpus, en
semitonos respecto a la media del hablante), para dibujarlo frente al del usuario.

La temperatura viene de la calibración out-of-fold (22_calibrar_toneperfect.py): el
modelo final se entrena con más datos que los de cada fold, así que es una aproximación.

Para registrar el artefacto como versión del modelo, scripts/51_registrar_modelo.py.

Uso: uv run python scripts/25_entrenar_cnn_final.py --method praat
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tonos.cnn import TrainingConfig
from tonos.training import train_artifact

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="praat")
ap.add_argument("--contours", default=None)
ap.add_argument("--temperature", default=None,
                help="temperature.json de la calibración de la CNN (por defecto, el de --method)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="outputs/cnn_final")
args = ap.parse_args()

data = np.load(args.contours or f"data/processed/contornos_toneperfect_{args.method}.npz", allow_pickle=True)
temperature_file = Path(args.temperature or f"outputs/calibracion_toneperfect/{args.method}/cnn/temperature.json")
temperature = json.loads(temperature_file.read_text(encoding="utf-8"))["temperature"]

device = "cuda" if torch.cuda.is_available() else "cpu"
artifact = train_artifact(data["contours"], data["tone"].astype(int), data["speaker"], args.method,
                          temperature, TrainingConfig(), device, args.seed)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
out_file = out / f"cnn_toneperfect_{args.method}.pt"
torch.save(artifact, out_file)
print(f"Modelo entrenado con {artifact['training']['n_samples']} sílabas, T={temperature:.3f} | guardado en {out_file}")
