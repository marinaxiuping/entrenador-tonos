"""Validación del conjunto de entrenamiento del modelo de Practicar (contornos de Tone Perfect).

Comprueba esquema, forma y rangos antes de entrenar, para que un contorno mal generado falle
aquí y no como una caída silenciosa de accuracy.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

REQUIRED_FIELDS = ("contours", "syllable", "tone", "speaker", "gender")
VALID_TONES = {1, 2, 3, 4}
VALID_GENDERS = {"F", "M"}
# Semitonos respecto a la media del hablante: más de una octava y media es un error de F0.
MAX_ABS_SEMITONES = 18.0
# Las sílabas sin voz suficiente quedan en NaN; si son muchas, el F0 se ha extraído mal.
MAX_UNVOICED_SHARE = 0.02


def validate_training_contours(arrays: Mapping[str, np.ndarray], n_points: int = 64) -> list[str]:
    """Lista de problemas encontrados; vacía si el conjunto es válido."""
    missing = [field for field in REQUIRED_FIELDS if field not in arrays]
    if missing:
        return [f"faltan los campos {missing}"]
    contours = arrays["contours"]
    problems = []
    if contours.ndim != 2 or contours.shape[1] != n_points:
        problems.append(f"contours tiene forma {contours.shape}; se esperaba (N, {n_points})")
    n_rows = contours.shape[0]
    for field in REQUIRED_FIELDS[1:]:
        if len(arrays[field]) != n_rows:
            problems.append(f"{field} tiene {len(arrays[field])} filas y contours {n_rows}")
    if problems:
        return problems

    unknown_tones = set(np.unique(arrays["tone"]).tolist()) - VALID_TONES
    if unknown_tones:
        problems.append(f"tonos desconocidos: {sorted(unknown_tones)}")
    unknown_genders = set(np.unique(arrays["gender"]).tolist()) - VALID_GENDERS
    if unknown_genders:
        problems.append(f"géneros desconocidos: {sorted(unknown_genders)}")
    unvoiced_share = float(np.isnan(contours).all(axis=1).mean())
    if unvoiced_share > MAX_UNVOICED_SHARE:
        problems.append(f"{unvoiced_share:.1%} de sílabas sin contorno (máximo {MAX_UNVOICED_SHARE:.0%})")
    largest = float(np.nanmax(np.abs(contours))) if np.isfinite(contours).any() else 0.0
    if largest > MAX_ABS_SEMITONES:
        problems.append(f"contorno de {largest:.1f} semitonos (máximo {MAX_ABS_SEMITONES})")
    return problems
