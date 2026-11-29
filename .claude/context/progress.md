# Progreso

El detalle de cada paso está en los notebooks (`01` Tone Perfect, `02` escalera de dominio, OMPAL y tesis). La memoria se retiró del repo el 2026-11-29 (sigue en el commit `5396f52`). Las decisiones con fecha y motivo, en `decisions.md`.

## Estado (2026-11-29): listo para la exposición del 2026-12-09
- Solo se evalúa la exposición oral: no piden memoria ni documentos. Los enunciados de las entregas 02-04 (orientativos) están en `sources/`.
- Experimentos cerrados: peldaño 0 (Tone Perfect), peldaño 1 (AISHELL-3, contexto, léxico, contrafactuales, 3 semillas) y peldaño 2 (OMPAL: jueces, profesores, AUC pareada, umbral, detector, cota del juez de Practicar). Scripts 01-49.
- Tesis (en `decisions.md`, notebook 02 sección 9, Resultados): cómo se evalúa a un juez decide cuál parece mejor; solo los errores reales miden lo que la app necesita.
- App: Practicar, Jugar, «¿Quién corrige?» (5 jueces, el detector entrenado con OMPAL incluido) y Resultados, con diseño «estudio oscuro». Local, imagen Docker y Space de Hugging Face con ZeroGPU (`Eskarcho/entrenador-tonos`), funcionando.
- Calidad: 49 tests (cobertura 58 %), CI con quality gate en `.github/workflows/ci.yml` (ruff, cobertura ≥ 50 %, pip-audit, detect-secrets). Repo en GitHub al día con `origin/main` (último commit `e42c505`).

## Sesión del 2026-11-29 (resumen)
Revisados los enunciados del máster (`pdfs/`, copiados a `sources/` como .md): el proyecto cubre su contenido pero no los documentos `docs/entregas/`; la usuaria confirma que son orientativos, que solo cuenta la exposición y que el proyecto final es el 9 de diciembre. Rediseño visual «estudio oscuro» (`frontend/src/styles.css` reescrito; un color por tono con la clase `tone-N`: T1 azul, T2 lima, T3 ámbar, T4 rosa; títulos en negrita grandes, brillos, degradados y animaciones), revisado con capturas y subido al Space. Retirados `docs/memoria/` y `docs/planificacion/` (siguen en el commit `5396f52`); la decisión del alineamiento de AISHELL-3 pasó a `decisions.md` (fila del 2026-11-15). Revisión de organización del repo: bien; detalles menores abajo. Commits `01b9779` y `e42c505` hechos y subidos por la usuaria.

## Cifras clave
- Tone Perfect (hablante no visto): LightGBM 0,983 · CNN 0,988 · HuBERT 0,990. CNN calibrada (T 1,28) en la app.
- AISHELL-3: modelo de la app 0,566 · CNN en dominio 0,768 · frase 0,833 · HuBERT 0,966 · léxico sin audio 0,934.
- Contrafactual de cambio de tono (`34`): detecta CNN 0,675 · frase 0,598 · HuBERT 0,310.
- OMPAL (17.001 sílabas, 46 alumnos): AUC CNN 0,831 · frase 0,830 · HuBERT 0,859 (HuBERT − CNN +0,028 [0,016; 0,040]). Al 10 % de falsa alarma: 0,52 / 0,49 / 0,53; detector entrenado con alumnos 0,68 (gana en las 5 particiones). Juez de Practicar en habla continua: AUC 0,780 (solo cota).

## Pendiente
- **Siguiente sesión: preparar la presentación del TFM.** Antes de empezar, preguntar a la usuaria duración, formato (deck en claude.ai o .pptx), si hará demo en directo y ante quién. Ideas previstas en «Avisos» (última línea).
- Sin probar: el diseño nuevo con micrófono real en el Space y en Safari/Firefox.
- Detalles menores del repo, opcionales: `scripts/11_analizar_etiquetas_aishell3.py` no está en el README; `.gitignore` repite `data/aishell3_hablantes.txt` (ya cubierto por `/data/`). No renumerar los scripts (huecos 08, 13-14, 17-20 documentados).

- Rúbrica de madurez MLOps (2026-11-29, `~/Downloads/rubrica-madurez.md`): 38/76 = 5,0 antes de las mejoras baratas (LICENSE, CONTRIBUTING, model card, entry point, gates de CI, tests de salud y latencia, HEALTHCHECK, documentación de API, artefactos y `data/`), aplicadas el mismo día y pendientes de commit. Faltan registro y promoción del modelo (challenger/champion), versionado de datos y observabilidad (0/6).

## Fuera de alcance
Hispanohablantes (camino crítico original, no se pudo grabar), motor adaptativo (E), evaluación perceptiva de la voz corregida, consejo de Practicar sin probar con alumnos, ajuste fino de HuBERT y entrenar con errores fabricados midiendo en OMPAL.

## Para retomar
```powershell
copy .env.example .env   # si no existe
cd frontend; npm ci; npm run build; cd ..
uv run --env-file .env tonos-api --port 8000   # http://localhost:8000
uv run pytest
```
Orden completo de los scripts en el README. Si cambian resultados: regenerar el notebook 02 (`38` + nbconvert), `36` (Resultados). Para `print` con hanzi en consola: `PYTHONIOENCODING=utf-8`.

## Avisos
- Las tasas de la demo (`48`) no son una evaluación: siguen por encima de `34` (CNN 0,88 frente a 0,675) por una causa no identificada (descartados el criterio de frases y los hablantes). Citar solo `34`.
- Supuesto sin verificar en `43`: la posición del voto en el JSON de OMPAL es siempre el mismo anotador.
- El entrenamiento del detector usa parámetros de scikit-learn 1.9 (`use_legacy_attributes`); en el Space (Python 3.10, scikit-learn 1.7) solo se infiere, así que no afecta.
- `npm audit`: ReDoS en picomatch (herramienta de build de Vite), sin arreglo salvo bajar a Vite 6. No llega al navegador.
- Presentación interna prevista: abrir con la demo «¿Quién corrige?» y la tabla que se invierte; llevar respondido falta de hispanohablantes, ajuste fino frente a aumentación contrafactual, errores sintéticos frente a reales y licencia CC BY-NC de Tone Perfect, y privacidad (voces de los corpus identificadas solo por código; la API no guarda las grabaciones).
