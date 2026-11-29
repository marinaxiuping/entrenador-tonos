"""Catálogo de datos versionado: SHA-256 y tamaño de los corpus descargados y de los datos procesados.

Escribe data/catalog.json, que sí se versiona. Con --check no escribe: compara los ficheros
presentes con el catálogo y sale con código 1 si alguno ha cambiado.

Uso: uv run python scripts/50_catalogar_datos.py [--check]
"""

import argparse
import sys
from pathlib import Path

from tonos.data_version import catalog_entry, mismatched_entries, read_catalog, write_catalog

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog.json"

DATASETS = {
    "tone_perfect_mp3": ("data/raw/tone_perfect_all_mp3.zip", "Tone Perfect (MSU), audio; descarga manual"),
    "tone_perfect_xml": ("data/raw/tone_perfect_all_xml.zip", "Tone Perfect (MSU), metadatos; descarga manual"),
    "ompal": ("data/raw/ompal/OMPAL-corpus-main.zip", "OMPAL, zip del repositorio del corpus"),
    "aishell3_hablantes": ("data/aishell3_hablantes.txt", "Hablantes elegidos de AISHELL-3 (scripts/09)"),
    "contornos_toneperfect_praat": ("data/processed/contornos_toneperfect_praat.npz",
                                    "Contornos de F0 de Tone Perfect; entrena el modelo de Practicar (scripts/03)"),
    "feats_toneperfect_praat": ("data/processed/feats_toneperfect_praat.parquet",
                                "Rasgos de F0 de Tone Perfect para LightGBM (scripts/03)"),
    "silabas_aishell3_praat": ("data/processed/silabas_aishell3_praat.parquet",
                               "Sílabas alineadas de AISHELL-3 (scripts/15)"),
    "contornos_aishell3_praat": ("data/processed/contornos_aishell3_praat.npz",
                                 "Contornos de F0 de AISHELL-3 (scripts/15)"),
    "silabas_ompal": ("data/processed/silabas_ompal.parquet", "Sílabas alineadas de OMPAL (scripts/40)"),
    "contornos_ompal_praat": ("data/processed/contornos_ompal_praat.npz", "Contornos de F0 de OMPAL (scripts/40)"),
    "embeddings_ompal_hubert": ("data/processed/embeddings_ompal_hubert.npz",
                                "Embeddings de HuBERT de OMPAL (scripts/45)"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true", help="comprobar los ficheros presentes en vez de reescribir")
args = ap.parse_args()

if args.check:
    changed = mismatched_entries(ROOT, read_catalog(CATALOG))
    print("Todo coincide con el catálogo" if not changed else f"Cambiados respecto al catálogo: {changed}")
    sys.exit(1 if changed else 0)

missing = [path for path, _ in DATASETS.values() if not (ROOT / path).exists()]
if missing:
    sys.exit(f"Faltan ficheros; genera o descarga primero: {missing}")
entries = {name: catalog_entry(ROOT, path, description) for name, (path, description) in DATASETS.items()}
write_catalog(CATALOG, entries)
print(f"{len(entries)} entradas en {CATALOG.relative_to(ROOT)}")
