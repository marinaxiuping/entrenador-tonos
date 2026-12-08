# Progreso

El detalle de cada paso está en los notebooks (`01` Tone Perfect, `02` escalera de dominio, OMPAL y tesis). La memoria se retiró del repo el 2026-11-29 (sigue en el commit `5396f52`). Las decisiones con fecha y motivo, en `decisions.md`.

## Estado (2026-12-08): listo para la exposición del 2026-12-09
- Solo se evalúa la exposición oral: no piden memoria ni documentos. Los enunciados de las entregas 02-04 (orientativos) están en `sources/`.
- Experimentos cerrados: peldaño 0 (Tone Perfect), peldaño 1 (AISHELL-3, contexto, léxico, contrafactuales, 3 semillas) y peldaño 2 (OMPAL: jueces, profesores, AUC pareada, umbral, detector, cota del juez de Practicar). Scripts 01-49.
- Tesis (en `decisions.md`, notebook 02 sección 9, Resultados): cómo se evalúa a un juez decide cuál parece mejor; solo los errores reales miden lo que la app necesita. En el README y la presentación se cuenta como el criterio para elegir el corrector del producto.
- App: Practicar, Jugar, «¿Quién corrige?» (5 jueces, el detector entrenado con OMPAL incluido) y Resultados, con diseño «estudio oscuro». Local, imagen Docker y Space de Hugging Face con ZeroGPU (`Eskarcho/entrenador-tonos`), funcionando.
- Calidad: 81 tests (cobertura 67 %), CI con quality gate (ruff, cobertura ≥ 50 %, pip-audit, detect-secrets, smoke test de entrenamiento). Commit `b98f494` (mejoras baratas) hecho por la usuaria, sin push; las mejoras caras, sin commit.
- MLOps (2026-11-29): registro `models/registry/` (v1 baseline/champion, v2 challenger rechazada), catálogo de datos `data/catalog.json`, logs JSON + `tonos-monitor` (drift PSI), Kubernetes en `deploy/k8s/` verificado en minikube, release a PyPI en tags `v*`. Versión del paquete 0.2.0. Detalle en README («Ciclo del modelo», «Observabilidad», «Despliegue», «Publicación») y `decisions.md`.

## Sesión del 2026-11-29 (resumen)
Revisados los enunciados del máster (`pdfs/`, copiados a `sources/` como .md): el proyecto cubre su contenido pero no los documentos `docs/entregas/`; la usuaria confirma que son orientativos, que solo cuenta la exposición y que el proyecto final es el 9 de diciembre. Rediseño visual «estudio oscuro» (`frontend/src/styles.css` reescrito; un color por tono con la clase `tone-N`: T1 azul, T2 lima, T3 ámbar, T4 rosa; títulos en negrita grandes, brillos, degradados y animaciones), revisado con capturas y subido al Space. Retirados `docs/memoria/` y `docs/planificacion/` (siguen en el commit `5396f52`); la decisión del alineamiento de AISHELL-3 pasó a `decisions.md` (fila del 2026-11-15). Revisión de organización del repo: bien; detalles menores abajo. Commits `01b9779` y `e42c505` hechos y subidos por la usuaria.

## Sesión del 2026-12-08 (resumen)
Enfoque de la presentación cambiado a producto/solución (vídeo de ~4 min, público de negocio). Guion palabra por palabra en primera persona, con la experiencia de la usuaria estudiando chino como gancho. Deck de 10 diapositivas en claude.ai (privado), estética de la app, previsualizado con Edge. Retirada la monetización por decisión de la usuaria. Ajustes de rigor: «Probado con 46 alumnos reales» (el detector del 68 % está en «¿Quién corrige?», Practicar usa la CNN: llevarlo allí es el siguiente paso) y «Preparado para producción» (no «en producción»: Kubernetes solo en minikube, Space sin el código de registro y logs). README reescrito con el mismo enfoque (problema, app, por qué fiarse del corrector) y arreglada una fila suelta en «Despliegue». Commit pendiente, a cargo de la usuaria.

## Cifras clave
- Tone Perfect (hablante no visto): LightGBM 0,983 · CNN 0,988 · HuBERT 0,990. CNN calibrada (T 1,28) en la app.
- AISHELL-3: modelo de la app 0,566 · CNN en dominio 0,768 · frase 0,833 · HuBERT 0,966 · léxico sin audio 0,934.
- Contrafactual de cambio de tono (`34`): detecta CNN 0,675 · frase 0,598 · HuBERT 0,310.
- OMPAL (17.001 sílabas, 46 alumnos): AUC CNN 0,831 · frase 0,830 · HuBERT 0,859 (HuBERT − CNN +0,028 [0,016; 0,040]). Al 10 % de falsa alarma: 0,52 / 0,49 / 0,53; detector entrenado con alumnos 0,68 (gana en las 5 particiones). Juez de Practicar en habla continua: AUC 0,780 (solo cota).

## Pendiente
- **2026-12-08: preparando la presentación (exposición el 2026-12-09).** Enfoque: producto/solución (ver `decisions.md`). Entrega: repo en GitHub + presentación, sin memoria. Vídeo de ~4 min, público de negocio, demo grabada (local o Space). Guion y deck de 10 diapositivas, sin monetización (decisión de la usuaria) (claude.ai, privado) hechos; cifras de mercado en `sources/2026-12-08_brief_mercado-y-problema.md`. Pendiente: nombre y anécdota en el deck, cronometrar, grabar la demo en Chrome o Edge. Ideas previstas en «Avisos» (última línea).
- Sin probar: el diseño nuevo con micrófono real en el Space y en Safari/Firefox.
- Detalle menor, opcional: `scripts/11_analizar_etiquetas_aishell3.py` no está en el README. No renumerar los scripts (huecos 08, 13-14, 17-20 documentados).
- Rúbrica de madurez MLOps (`~/Downloads/rubrica-madurez.md`): 38/76 = 5,0 al empezar el 2026-11-29; con todas las mejoras quedan sin cumplir PyPI y Docker Hub (hay que publicar con las cuentas de la usuaria: README, «Publicación») y la reproducción completa de los scripts 01-49, no verificada.
- Space sin actualizar con el código del registro y los logs (funciona con el anterior).

## Fuera de alcance
Hispanohablantes (camino crítico original, no se pudo grabar), motor adaptativo (E), evaluación perceptiva de la voz corregida, consejo de Practicar sin probar con alumnos, ajuste fino de HuBERT y entrenar con errores fabricados midiendo en OMPAL.

## Para retomar
```powershell
copy .env.example .env   # si no existe
cd frontend; npm ci; npm run build; cd ..
uv run --env-file .env tonos-api --port 8000   # http://localhost:8000
uv run pytest --cov
uv run tonos-monitor --log-file <logs.jsonl>   # informe y drift
```
Orden completo de los scripts en el README. Si cambian resultados: regenerar el notebook 02 (`38` + nbconvert), `36` (Resultados). Para `print` con hanzi en consola: `PYTHONIOENCODING=utf-8`.

## Avisos
- Las tasas de la demo (`48`) no son una evaluación: siguen por encima de `34` (CNN 0,88 frente a 0,675) por una causa no identificada (descartados el criterio de frases y los hablantes). Citar solo `34`.
- Supuesto sin verificar en `43`: la posición del voto en el JSON de OMPAL es siempre el mismo anotador.
- El entrenamiento del detector usa parámetros de scikit-learn 1.9 (`use_legacy_attributes`); en el Space (Python 3.10, scikit-learn 1.7) solo se infiere, así que no afecta.
- `npm audit`: ReDoS en picomatch (herramienta de build de Vite), sin arreglo salvo bajar a Vite 6. No llega al navegador.
- Presentación interna prevista: abrir con la demo «¿Quién corrige?» y la tabla que se invierte; llevar respondido falta de hispanohablantes, ajuste fino frente a aumentación contrafactual, errores sintéticos frente a reales y licencia CC BY-NC de Tone Perfect, y privacidad (voces de los corpus identificadas solo por código; la API no guarda las grabaciones).
