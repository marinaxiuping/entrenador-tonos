"""Tests de datos: esquema, forma y rangos del conjunto de entrenamiento, e integridad del catálogo.

Los de integridad leen los ficheros versionados (data/catalog.json y models/registry/). El último
solo corre si están los datos procesados, que no se versionan.
"""

from pathlib import Path

import numpy as np
import pytest

from tonos.data_checks import validate_training_contours
from tonos.data_version import (
    catalog_entry,
    file_sha256,
    find_by_hash,
    mismatched_entries,
    read_catalog,
    write_catalog,
)
from tonos.registry import load_registry

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog.json"
REGISTRY_DIR = ROOT / "models" / "registry"


def training_arrays(n: int = 8, n_points: int = 64) -> dict[str, np.ndarray]:
    return {
        "contours": np.linspace(-3, 3, n * n_points).reshape(n, n_points),
        "syllable": np.array(["ma"] * n, dtype=object),
        "tone": np.arange(n) % 4 + 1,
        "speaker": np.array(["FV1", "MV1"] * (n // 2), dtype=object),
        "gender": np.array(["F", "M"] * (n // 2), dtype=object),
    }


class TestValidateTrainingContours:
    def test_accepts_a_valid_set(self):
        assert validate_training_contours(training_arrays()) == []

    def test_reports_missing_fields(self):
        arrays = training_arrays()
        del arrays["speaker"]

        assert "speaker" in validate_training_contours(arrays)[0]

    def test_reports_a_wrong_contour_length(self):
        assert "forma" in validate_training_contours(training_arrays(n_points=32))[0]

    def test_reports_rows_that_do_not_line_up(self):
        arrays = training_arrays()
        arrays["tone"] = arrays["tone"][:-1]

        assert "filas" in validate_training_contours(arrays)[0]

    def test_reports_unknown_tones(self):
        arrays = training_arrays()
        arrays["tone"][0] = 5

        assert any("tonos" in problem for problem in validate_training_contours(arrays))

    def test_reports_too_many_unvoiced_syllables(self):
        arrays = training_arrays()
        arrays["contours"][0] = np.nan

        assert any("sin contorno" in problem for problem in validate_training_contours(arrays))

    def test_reports_out_of_range_contours(self):
        arrays = training_arrays()
        arrays["contours"][0, 0] = 40.0

        assert any("semitonos" in problem for problem in validate_training_contours(arrays))


class TestCatalog:
    def test_round_trip_and_change_detection(self, tmp_path):
        data_file = tmp_path / "datos.bin"
        data_file.write_bytes(b"version 1")
        catalog_file = tmp_path / "catalog.json"
        write_catalog(catalog_file, {"datos": catalog_entry(tmp_path, "datos.bin", "prueba")})

        catalog = read_catalog(catalog_file)
        assert find_by_hash(catalog, file_sha256(data_file)) == "datos"
        assert mismatched_entries(tmp_path, catalog) == []

        data_file.write_bytes(b"version 2")
        assert mismatched_entries(tmp_path, catalog) == ["datos"]


class TestVersionedIntegrity:
    def test_every_registered_version_was_trained_on_catalogued_data(self):
        catalog = read_catalog(CATALOG)
        for version in load_registry(REGISTRY_DIR)["versions"]:
            assert find_by_hash(catalog, version["data"]["sha256"]) == version["data"]["catalog"]

    def test_registered_artifacts_match_their_hash(self):
        for version in load_registry(REGISTRY_DIR)["versions"]:
            assert file_sha256(REGISTRY_DIR / version["file"]) == version["sha256"]

    def test_processed_training_data_matches_the_catalog(self):
        entry = read_catalog(CATALOG)["contornos_toneperfect_praat"]
        path = ROOT / entry.path
        if not path.exists():
            pytest.skip("datos procesados no disponibles (no se versionan)")

        assert file_sha256(path) == entry.sha256
        assert validate_training_contours(np.load(path, allow_pickle=True)) == []
