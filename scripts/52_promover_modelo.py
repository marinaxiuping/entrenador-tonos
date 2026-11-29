"""Promoción del modelo: compara challenger con champion y mueve champion si procede.

El criterio (tonos.registry.decide_promotion) se aplica sin intervención: la challenger pasa a
champion si mejora la accuracy con hablante no visto en al menos 0,002 sin empeorar la del peor
hablante. Cada decisión queda en el historial de models/registry/registry.json. Para servir la
nueva champion basta con reiniciar la API, que la carga al arrancar.

Uso: uv run python scripts/52_promover_modelo.py
"""

import argparse
from datetime import date

from tonos.registry import promote_challenger

ap = argparse.ArgumentParser()
ap.add_argument("--registry", default="models/registry")
args = ap.parse_args()

decision = promote_challenger(args.registry, date.today().isoformat())
print(("Promovida: " if decision.promote else "No se promueve: ") + decision.reason)
