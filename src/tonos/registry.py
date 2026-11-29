"""Registro de versiones del modelo de Practicar en una carpeta versionada con git.

Estructura de ``models/registry/``:
  registry.json   versiones (métricas, datos, firma, baseline de monitorización), alias e
                  historial de promociones
  v<N>/model.pt   artefacto de cada versión, inmutable una vez registrado

Alias: ``baseline`` es la primera versión, ``champion`` la que sirve la API y ``challenger``
la última candidata registrada. La promoción solo mueve ``champion``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from tonos.data_version import file_sha256

REGISTRY_FILE = "registry.json"
MODEL_FILE = "model.pt"
PROMOTION_METRIC = "accuracy_hablante_no_visto"
GUARD_METRIC = "accuracy_peor_hablante"
# Por debajo de esta mejora la diferencia es del orden de la que da cambiar la semilla.
MIN_PROMOTION_GAIN = 0.002


class RegistryError(Exception):
    pass


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reason: str


def signature_for(artifact: dict) -> dict:
    """Esquema de entrada y salida del modelo, comprobado al cargarlo."""
    return {
        "entrada": {"nombre": "contorno", "dtype": "float32", "forma": [None, 2, artifact["n_points"]],
                    "descripcion": "F0 en semitonos respecto a la media del hablante y su derivada"},
        "salida": {"nombre": "probabilidades", "dtype": "float32", "forma": [None, len(artifact["tones"])],
                   "clases": artifact["tones"], "descripcion": "calibradas con temperature scaling"},
    }


def check_signature(signature: dict, artifact: dict) -> None:
    expected = signature_for(artifact)
    if signature["entrada"]["forma"] != expected["entrada"]["forma"] or \
            signature["salida"]["clases"] != expected["salida"]["clases"]:
        raise RegistryError("el artefacto no cumple la firma registrada")


def load_registry(registry_dir: str | Path) -> dict:
    path = Path(registry_dir) / REGISTRY_FILE
    if not path.exists():
        return {"model": "cnn-practicar", "aliases": {}, "versions": [], "promotions": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry_dir: str | Path, registry: dict) -> None:
    path = Path(registry_dir) / REGISTRY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def version_entry(registry: dict, version: int) -> dict:
    entry = next((v for v in registry["versions"] if v["version"] == version), None)
    if entry is None:
        raise RegistryError(f"no existe la versión {version}")
    return entry


def alias_entry(registry: dict, alias: str) -> dict:
    if alias not in registry["aliases"]:
        raise RegistryError(f"el alias {alias!r} no está asignado")
    return version_entry(registry, registry["aliases"][alias])


def register_version(registry_dir: str | Path, artifact_file: str | Path, metadata: dict, registered_on: str) -> int:
    """Copia el artefacto a v<N>/ y lo añade al registro. La primera versión queda como baseline
    y champion; las siguientes, como challenger."""
    registry_dir = Path(registry_dir)
    registry = load_registry(registry_dir)
    version = max((v["version"] for v in registry["versions"]), default=0) + 1
    target = registry_dir / f"v{version}" / MODEL_FILE
    target.parent.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(artifact_file, target)
    registry["versions"].append({"version": version, "file": f"v{version}/{MODEL_FILE}",
                                 "sha256": file_sha256(target), "registered_on": registered_on, **metadata})
    if version == 1:
        registry["aliases"].update(baseline=1, champion=1)
    else:
        registry["aliases"]["challenger"] = version
    save_registry(registry_dir, registry)
    return version


def resolve_model_file(registry_dir: str | Path, alias: str = "champion") -> tuple[Path, dict]:
    """Ruta del artefacto de un alias, tras comprobar que sus bytes son los registrados."""
    registry_dir = Path(registry_dir)
    entry = alias_entry(load_registry(registry_dir), alias)
    path = registry_dir / entry["file"]
    if file_sha256(path) != entry["sha256"]:
        raise RegistryError(f"{path} no coincide con el hash registrado")
    return path, entry


def decide_promotion(champion_metrics: dict, challenger_metrics: dict,
                     min_gain: float = MIN_PROMOTION_GAIN) -> PromotionDecision:
    gain = challenger_metrics[PROMOTION_METRIC] - champion_metrics[PROMOTION_METRIC]
    if gain < min_gain:
        return PromotionDecision(False, f"{PROMOTION_METRIC} mejora {gain:+.4f}, por debajo de {min_gain}")
    if challenger_metrics[GUARD_METRIC] < champion_metrics[GUARD_METRIC]:
        return PromotionDecision(False, f"{PROMOTION_METRIC} mejora {gain:+.4f} pero empeora {GUARD_METRIC}")
    return PromotionDecision(True, f"{PROMOTION_METRIC} mejora {gain:+.4f} sin empeorar {GUARD_METRIC}")


def promote_challenger(registry_dir: str | Path, decided_on: str) -> PromotionDecision:
    """Compara challenger con champion, mueve champion si procede y deja la decisión en el historial."""
    registry = load_registry(registry_dir)
    champion, challenger = alias_entry(registry, "champion"), alias_entry(registry, "challenger")
    decision = decide_promotion(champion["metrics"], challenger["metrics"])
    registry["promotions"].append({
        "decided_on": decided_on, "champion": champion["version"], "challenger": challenger["version"],
        "metric": PROMOTION_METRIC, "champion_value": champion["metrics"][PROMOTION_METRIC],
        "challenger_value": challenger["metrics"][PROMOTION_METRIC],
        "promoted": decision.promote, "reason": decision.reason,
    })
    if decision.promote:
        registry["aliases"]["champion"] = challenger["version"]
    save_registry(registry_dir, registry)
    return decision
