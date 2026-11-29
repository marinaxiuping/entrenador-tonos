"""Versionado de datos por hash: el catálogo (data/catalog.json) fija qué ficheros se usaron.

Los corpus no se pueden redistribuir todos (Tone Perfect es CC BY-NC) y pesan cientos de MB,
así que no se versionan en git: se versiona su SHA-256. Quien reproduzca el trabajo descarga los
corpus, regenera los datos procesados y comprueba con el catálogo que son los mismos bytes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class CatalogEntry:
    path: str
    sha256: str
    bytes: int
    description: str


def file_sha256(path: str | Path) -> str:
    """Hash por bloques, para no cargar en memoria ficheros de cientos de MB."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def catalog_entry(root: Path, relative_path: str, description: str) -> CatalogEntry:
    path = root / relative_path
    return CatalogEntry(relative_path, file_sha256(path), path.stat().st_size, description)


def read_catalog(path: str | Path) -> dict[str, CatalogEntry]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: CatalogEntry(**entry) for name, entry in raw["datasets"].items()}


def write_catalog(path: str | Path, entries: dict[str, CatalogEntry]) -> None:
    content = {"datasets": {name: asdict(entry) for name, entry in sorted(entries.items())}}
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def find_by_hash(catalog: dict[str, CatalogEntry], sha256: str) -> str | None:
    return next((name for name, entry in catalog.items() if entry.sha256 == sha256), None)


def mismatched_entries(root: Path, catalog: dict[str, CatalogEntry]) -> list[str]:
    """Nombres de las entradas presentes en disco cuyo hash ya no coincide con el catálogo."""
    return [name for name, entry in catalog.items()
            if (root / entry.path).exists() and file_sha256(root / entry.path) != entry.sha256]
