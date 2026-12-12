# Entrenador de tonos del mandarín

Un corrector personal para los tonos del mandarín: te escucha, te dice qué tono has dicho y te deja oír tu propia voz corregida. Trabajo de Fin de Máster (Máster en Data Science & IA, Evolve Academy).

- **App desplegada:** Space de Hugging Face [Eskarcho/entrenador-tonos](https://huggingface.co/spaces/Eskarcho/entrenador-tonos).
- **Notebooks:** [01, Tone Perfect](notebooks/01_tone_perfect_pipeline.ipynb) y [02, escalera de dominio](notebooks/02_escalera_dominio.ipynb), con cada paso y cada decisión.
- **Modelo de Practicar:** [model card](models/MODEL_CARD.md). **Licencia:** MIT para el código; los datos y modelos derivados siguen la licencia de su corpus ([LICENSE](LICENSE)). **Contribuir:** [CONTRIBUTING.md](CONTRIBUTING.md).

## Probar la app

1. Abre el Space [Eskarcho/entrenador-tonos](https://huggingface.co/spaces/Eskarcho/entrenador-tonos) con Chrome o Edge (Safari y Firefox no se han probado).
2. Si el Space está en pausa por inactividad, pulsa «Restart this Space» y espera a que pase a `Running`.
3. Acepta el permiso del micrófono cuando el navegador lo pida.
4. En **Practicar**, calibra primero tu voz: graba *ma* en los cuatro tonos y pulsa «Calcular mi perfil». Después elige una sílaba y grábala.
5. **¿Quién corrige?** y **Resultados** no usan el micrófono.

Para ejecutarla en local, sigue [Instalación](#instalación).

## El problema

En mandarín el tono cambia la palabra: *mā* es «madre» y *mǎ*, «caballo». Quien aprende chino no oye sus propios errores de tono, y un profesor no puede corregir cada sílaba que practica. Más de 30 millones de personas estudian chino en el mundo ([fuentes](sources/2026-12-08_brief_mercado-y-problema.md)). Un corrector automático solo ayuda si acierta con alumnos: si da por bueno lo que está mal, el alumno practica el error.

## La aplicación

- **Practicar:** calibras tu voz con *ma* en los cuatro tonos, eliges una sílaba, grabas y ves tu curva de tono frente a la objetivo, el veredicto de una CNN calibrada, la voz de un nativo y tu propia voz corregida con WORLD.
- **Jugar:** habitaciones con dos puertas, cada una con un tono, y un cartel con la sílaba que hay que decir. El modelo de Practicar decide qué tono has dicho: el pedido abre la puerta buena; el de la otra abre la trampa y cualquier otro tono no abre ninguna, y en los dos casos pierdes una de tus tres vidas. Llegas tan lejos como puedas y al final ves el resumen.
- **¿Quién corrige?:** cambias el tono de una sílaba en una frase real de AISHELL-3 y ves qué dicen cinco jueces: CNN por sílaba, CNN + BiGRU, HuBERT, un detector entrenado con errores reales de alumnos y una línea base léxica que no oye el audio.
- **Resultados:** las cifras del trabajo, leídas de las salidas de los experimentos.

## Por qué fiarse del corrector

Antes de elegir el corrector hay que decidir cómo medirlo, y cada prueba corona a un juez distinto. Con nativos gana HuBERT (0,966 en habla continua); con errores fabricados cambiando el tono con WORLD gana una CNN sobre el contorno de F0 (detecta el 67,5 % de los cambios frente al 31 %); con errores reales de 46 alumnos (OMPAL), HuBERT vuelve a quedar primero (AUC +0,028 [0,016; 0,040]) y con la misma tasa de falsas alarmas los jueces casi empatan. Solo la última prueba mide lo que la app necesita. Con ella, entrenar con los errores de los alumnos sube la detección del 53 % al 68 % con un 10 % de falsas alarmas. Ese detector ya está en «¿Quién corrige?»; Practicar usa todavía la CNN calibrada, y llevarlo allí es el siguiente paso.

## Estructura

```
src/tonos/        paquete: F0, modelos, evaluación, inferencia, demo y API
scripts/          experimentos numerados (01-52): cada uno lee datos y escribe en outputs/
notebooks/        explicación de cada paso (el 02 lo genera scripts/38)
frontend/         React + Vite (la API sirve el build en /)
models/           registro del modelo de Practicar (registry/) y paquete de la demo (versionados)
tests/            pytest (sin descargas; el test de latencia carga el champion del registro)
deploy/           Space de Hugging Face (SDK Gradio, ZeroGPU) y manifiestos de Kubernetes (k8s/)
sources/          fuentes del proyecto: licencias, corpus y referencias (con INDEX.md)
```

Los datos no se versionan: de `data/` solo entran el README y el catálogo de hashes ([data/README.md](data/README.md)). De `outputs/` se versionan los informes (`.json`) y las figuras (`.png`) de cada experimento, pero no las predicciones, los arrays ni los logs.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/) y, para el frontend, Node 24.

```powershell
uv sync                     # versiones exactas de uv.lock (torch con CUDA)
copy .env.example .env      # configuración de la API (ver comentarios del fichero)
uv run pytest               # 81 tests; --cov añade la cobertura con el umbral de pyproject.toml
uv run ruff check .         # lint
cd frontend; npm ci; npm run build; cd ..
uv run --env-file .env tonos-api --port 8000   # http://localhost:8000
```

La app usa los modelos versionados en `models/`. La demo descarga `chinese-hubert-base` (~380 MB) la primera vez. La voz nativa de Practicar necesita las grabaciones de Tone Perfect (opcional, `TONOS_TONE_PERFECT_DIR`).

## Datos

| Corpus | Uso | Dónde | Licencia |
|---|---|---|---|
| [Tone Perfect](https://tone.lib.msu.edu) (MSU) | Peldaño 0, modelo de Practicar, voz nativa | Descarga manual en `data/raw/toneperfect/` | CC BY-NC 4.0 |
| [AISHELL-3](https://www.openslr.org/93/) | Peldaño 1, contrafactuales, demo | `scripts/09`, `10` (descarga parcial de 40 hablantes desde Hugging Face) | Apache 2.0 |
| [OMPAL](https://github.com/phantomhsieh/OMPAL-corpus) | Peldaño 2: errores reales de alumnos | Clonar en `data/raw/ompal/OMPAL-corpus-main/` | CC BY 4.0 |

Las fichas de licencia y cita están en [sources/](sources/INDEX.md). Tone Perfect se redistribuye en la app (voz nativa): el despliegue tiene que ser sin uso comercial y con atribución.

## Entrenar y obtener una predicción

Entrenar el modelo de Practicar necesita Tone Perfect en `data/raw/toneperfect/` y sus contornos de F0 (`scripts/01` a `03`). La versión nueva entra en el registro como challenger y solo pasa a champion si mejora. Para probar sin tocar el registro versionado, añade `--registry <copia de models/registry>` a `51` y `52`.

```powershell
uv run python scripts/50_catalogar_datos.py --check
uv run python scripts/51_registrar_modelo.py entrenar --seed <n> --description "..."
uv run python scripts/52_promover_modelo.py
```

Una predicción, con la API en marcha: primero el perfil de voz con *ma* en los cuatro tonos y después el análisis de una grabación (en PowerShell, `curl.exe`).

```bash
curl -F files=@ma1.mp3 -F files=@ma2.mp3 -F files=@ma3.mp3 -F files=@ma4.mp3 http://localhost:8000/api/calibrate
curl -F file=@ma3.mp3 -F reference_hz=<…> -F fmin=<…> -F fmax=<…> -F target_tone=3 http://localhost:8000/api/analyze
```

Verificado el 2026-12-12 en Windows 11 con una copia del registro: `50 --check` confirmó que los datos coinciden con el catálogo; `51 entrenar --seed 7` registró la v3 en 56 s (accuracy con hablante no visto 0,9875, T = 1,219); `52` no la promovió (mejora de −0,0002, por debajo de 0,002); con las grabaciones `ma1`-`ma4` de FV1, `/api/analyze` devolvió el tono 3 para `ma3` con probabilidad 0,996, y un fichero que no es audio, un 400.

## Reproducir los experimentos

Cada cifra sale de un script. En orden:

```powershell
# Peldaño 0: Tone Perfect
uv run python scripts/01_explorar_toneperfect.py
uv run python scripts/02_contornos_f0.py --method praat --n-per-cell 0
uv run python scripts/03_features_toneperfect.py --method praat
uv run python scripts/21_baseline_toneperfect.py --method praat
uv run python scripts/22_calibrar_toneperfect.py --method praat --set base
uv run python scripts/23_cnn_toneperfect.py --method praat
uv run python scripts/04_embeddings_toneperfect.py
uv run python scripts/24_lineal_embeddings_toneperfect.py
uv run python scripts/25_entrenar_cnn_final.py --method praat        # modelo de Practicar (v1 del registro)
uv run python scripts/26_evaluar_voz_corregida.py --per-cell 25
uv run python scripts/27_contorno_objetivo_personalizado.py
uv run python scripts/28_evaluar_calibracion.py

# Peldaño 1: AISHELL-3
uv run python scripts/09_seleccionar_hablantes.py --per-gender 20
uv run python scripts/10_descargar_aishell3.py --speakers-file data/aishell3_hablantes.txt
uv run python scripts/12_alinear_aishell3.py --speakers-file data/aishell3_hablantes.txt --out outputs/aishell3/alineamiento_40
uv run python scripts/15_contornos_aishell3.py
uv run python scripts/16_embeddings_aishell3.py
uv run python scripts/29_escalera_dominio_aishell3.py
uv run python scripts/30_contexto_f0_aishell3.py
uv run python scripts/31_hubert_aishell3.py
uv run python scripts/32_comparar_contexto_aishell3.py
uv run python scripts/37_curva_hablantes_aishell3.py
uv run python scripts/33_contrafactual_f0_plano.py
uv run python scripts/34_contrafactual_cambio_tono.py
# semillas 1 y 2 de 29, 30 y 34 con --train-seed y --out outputs/escalera_dominio/semillas/<carpeta>/semilla_<n>
uv run python scripts/39_resumir_semillas.py

# Peldaño 2: OMPAL
uv run python scripts/40_alinear_ompal.py
uv run python scripts/41_jueces_ompal.py
uv run python scripts/42_revisar_alineamiento_ompal.py   # audios para revisar el alineamiento a oído
uv run python scripts/43_analizar_ompal.py
uv run python scripts/44_umbral_ompal.py
uv run python scripts/45_embeddings_ompal.py
uv run python scripts/46_detector_errores_ompal.py
uv run python scripts/49_juez_practicar_ompal.py

# App: demo, detector, resultados y datos del frontend
uv run python scripts/35_preparar_laboratorio.py
uv run python scripts/47_detector_laboratorio.py
uv run python scripts/48_detector_errores_fabricados.py
uv run python scripts/36_exportar_resultados.py
uv run python scripts/05_exportar_silabas_toneperfect.py
uv run python scripts/06_exportar_guia_tonos.py
uv run python scripts/07_exportar_voces_referencia.py

# Ciclo del modelo: catálogo de datos, registro y promoción (sección «Ciclo del modelo»)
uv run python scripts/50_catalogar_datos.py
uv run python scripts/51_registrar_modelo.py entrenar --seed <n> --description "..."
uv run python scripts/52_promover_modelo.py

# Notebooks
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_tone_perfect_pipeline.ipynb
uv run python scripts/38_generar_notebook_02.py
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_escalera_dominio.ipynb
```

## API

La inferencia es **online**: cada grabación se analiza en una petición HTTP síncrona a una API FastAPI. No hay inferencia por lotes en la app; los scripts de `scripts/` evalúan por lotes, pero solo para los experimentos.

| Método y ruta | Entrada | Salida |
|---|---|---|
| `GET /api/health` | — | `{"status": "ok"}` |
| `POST /api/calibrate` | multipart: `files`, de 1 a 12 audios de una sílaba en los cuatro tonos | JSON `{reference_hz, fmin, fmax}`: perfil de voz |
| `POST /api/analyze` | multipart: `file`, `reference_hz`, `fmin`, `fmax`, `target_tone` (opcional, 1-4) | JSON `{tone, probabilities, contour_st, target_contour_st, correct}`: probabilidades calibradas y contornos de 64 puntos en semitonos |
| `POST /api/resynthesize` | multipart: `file`, `reference_hz`, `fmin`, `fmax`, `target_tone` | `audio/wav`: la grabación con el contorno del tono objetivo (WORLD) |
| `GET /api/reference-audio/{sílaba}/{tono}/{hablante}` | ruta, p. ej. `/ma/3/FV1` | `audio/mpeg`: grabación nativa de Tone Perfect |
| `GET /api/lab/utterances` | — | JSON: lista de frases `{id, speaker, gender, text, syllables[{hanzi, pinyin, tone, evaluable}]}` |
| `POST /api/lab/judge` | JSON `{utterance_id, syllable_index, imposed_tone}` | JSON `{original_tone, imposed_tone, audio_wav_base64, original_contour_st, judged_contour_st, verdicts[{judge, tone, probabilities, error_probability, alert}]}` |

Errores: 400 (formato de audio no soportado o demasiados ficheros), 413 (audio de más de `TONOS_MAX_UPLOAD_MB`), 422 (parámetros inválidos o grabación sin voz), 429 (límite de peticiones), 503 (componente opcional no instalado). Documentación interactiva con los esquemas completos en `/docs`. Formatos: wav, flac, ogg o mp3. Las rutas pesadas (`resynthesize`, `lab/judge`) admiten `TONOS_HEAVY_REQUESTS_PER_MINUTE` peticiones por minuto y cliente (30 por defecto). La API precalienta la demo al arrancar (`TONOS_LAB_WARM_UP`). Para desarrollar el frontend con recarga en caliente: `cd frontend; npm run dev` (Vite reenvía `/api`, ver `frontend/.env.example`).

## Artefactos y metadatos

| Artefacto | Dónde | Qué contiene |
|---|---|---|
| Modelo de Practicar | `models/registry/v<N>/model.pt` (versionado) | Pesos, temperatura, contornos objetivo y metadatos de entrenamiento ([model card](models/MODEL_CARD.md)) |
| Registro | `models/registry/registry.json` (versionado) | Por versión: hash, datos de entrenamiento, métricas, firma y baseline de monitorización. También los alias y el historial de promociones |
| Catálogo de datos | `data/catalog.json` (versionado) | SHA-256 y tamaño de los corpus y de los datos procesados |
| Paquete de la demo | `models/laboratorio/` (versionado) | Jueces de «¿Quién corrige?», revisión de HuBERT, detector de OMPAL y audios de las frases |
| Resultados de cada experimento | `outputs/<experimento>/` | `metrics.json` y figuras (`.png`), versionados; predicciones out-of-fold (`.parquet`) y logs (`.log`), no |
| Informe de cada versión entrenada | `outputs/registro/v<N>/` (versionado) | `metrics.json` de la validación por hablante y matriz de confusión |
| Logs de inferencia | `TONOS_LOG_FILE` (JSONL, no versionado) | Un evento por predicción; los lee `tonos-monitor` |
| Informe de monitorización | `TONOS_MONITOR_REPORT` (JSON) | Volumen, distribuciones, latencia y drift frente al baseline |
| Resultados que muestra la app | `frontend/src/data/resultados.json` (versionado) | Las cifras del trabajo, exportadas por `scripts/36` desde `outputs/` |

## Ciclo del modelo

**Datos versionados.** `scripts/50_catalogar_datos.py` escribe en `data/catalog.json` el SHA-256 de los corpus descargados y de los datos procesados. Con `--check` comprueba que los ficheros locales siguen coincidiendo. Cada versión del modelo guarda el hash de su conjunto de entrenamiento, y el registro se niega a añadir una versión entrenada con datos que no estén en el catálogo. `tests/test_data.py` comprueba el esquema, la forma y los rangos del conjunto de entrenamiento (`tonos.data_checks`) y la integridad del catálogo y del registro.

**Registro.** `models/registry/` guarda cada versión en `v<N>/model.pt` y la describe en `registry.json`. La firma es la entrada `(N, 2, 64)` `float32` (contorno en semitonos y su derivada) y la salida `(N, 4)` con las probabilidades calibradas de los tonos 1-4. La API la comprueba al cargar el modelo, junto con el hash del fichero. Hay tres alias:

| Alias | Versión | Significado |
|---|---|---|
| `baseline` | 1 | La primera versión: el modelo que servía la app antes del registro |
| `champion` | 1 | La que sirve la API (`TONOS_MODEL_ALIAS`) |
| `challenger` | 2 | La última candidata registrada: la misma receta con otra semilla |

**Promoción (automática con criterio fijo).** `scripts/52_promover_modelo.py` compara la challenger con la champion y mueve `champion` solo si la accuracy con hablante no visto mejora al menos 0,002 y la del peor hablante no empeora. La mejora mínima es del orden de la variación entre ejecuciones: la misma receta con semilla 0 da 0,9867 en una nueva ejecución, frente al 0,9877 registrado. La decisión queda en el historial de `registry.json`. La API carga la champion al arrancar, así que una promoción se aplica reiniciándola (`kubectl rollout restart deployment/tonos-api -n tonos`). La primera promoción, el 2026-11-29, rechazó la v2: 0,9854 frente a 0,9877.

**Reentrenamiento.** Se reentrena cuando el monitor alerta de drift de confianza en dos informes seguidos o cuando hay grabaciones nuevas etiquetadas. Para el modelo de la app, la mejor fuente son los errores de alumnos de OMPAL, que en el detector subieron la detección del 53 % al 68 %. El proceso es catalogar los datos (`50`), entrenar y registrar la candidata (`51 entrenar`), que valida los datos y deja el informe en `outputs/registro/`, y promoverla (`52`). El smoke test del CI (`tests/test_training.py`) recorre esa receta con datos sintéticos y una época en cada push.

## Observabilidad

La API escribe logs JSON, una línea por evento, en stdout y, si se define `TONOS_LOG_FILE`, también en un fichero JSONL. Cada línea lleva `ts`, `level`, `logger` y `message`, más los campos del evento: `modelo_cargado`, `prediccion` y `sin_voz`. El evento `prediccion` incluye `endpoint`, `model_version`, `latency_ms`, `tone`, `confidence`, `target_tone` y `correct`. No guarda ni el audio ni la IP del cliente.

`tonos-monitor` lee ese fichero y calcula el volumen por día, la distribución de tonos predichos, el histograma de confianza, la latencia p50/p95 y la tasa de aciertos del tono pedido. Con al menos 100 predicciones mide el drift con el PSI frente al baseline de la champion, que son sus predicciones out-of-fold de Tone Perfect, calibradas. Si algún PSI supera 0,25, registra un `alerta_drift` y sale con código 1. La señal útil es la confianza, porque el fallo conocido del modelo es el audio fuera de dominio. La distribución de tonos depende también de lo que elige practicar cada usuario. El umbral y el volumen mínimo están probados en `tests/test_monitoring.py`.

## Despliegue

**Docker (CPU).** El `Dockerfile` compila el frontend, instala las versiones de `uv.lock` con torch de CPU y descarga HuBERT al construir. Necesita las grabaciones de Tone Perfect en `data/raw/toneperfect/tone_perfect/`. La imagen ocupa 4,3 GB.

```powershell
docker build -t tonos-app .
docker run --rm -p 7860:7860 tonos-app   # http://localhost:7860
```

La imagen declara un `HEALTHCHECK` sobre `/api/health`. Para verificar el despliegue, `docker ps` tiene que mostrar el contenedor como `(healthy)` y `curl http://localhost:7860/api/health` tiene que devolver `{"status":"ok"}`.

**Hugging Face Spaces (gratuito).** Los Spaces con Docker son de pago, y el SDK Gradio gratuito solo ofrece ZeroGPU, que construye con Python 3.10 y exige al menos una función con `@spaces.GPU`. `deploy/preparar_space.py` monta en `deploy/hf_space/build/` (ignorada por git) un Space cuyo `app.py` arranca la misma API sin interfaz de Gradio y ejecuta en la GPU el juicio de la demo. Sus dependencias están en `deploy/hf_space/requirements.txt`, resuelto para Python 3.10 y regenerable con `--update-requirements`.

```powershell
cd frontend; npm run build; cd ..
uv run python deploy/preparar_space.py
uv run hf upload <usuario>/<space> deploy/hf_space/build . --repo-type space
```

Para verificarlo, el Space tiene que estar en `RUNNING` y `https://<usuario>-<space>.hf.space/api/health` tiene que devolver `{"status":"ok"}`.

**Kubernetes.** `deploy/k8s/` define, con kustomize, el namespace `tonos` y cuatro recursos:
- un Deployment de la API con probes de arranque, disponibilidad y vida sobre `/api/health`;
- un Service en el puerto 80;
- un PersistentVolumeClaim para los logs de inferencia;
- un CronJob que ejecuta `tonos-monitor` cada hora.

En un clúster local (minikube) se aplica así:

```powershell
docker build -t tonos-app:0.2.0 .
minikube image load tonos-app:0.2.0
kubectl apply -k deploy/k8s
kubectl rollout status deployment/tonos-api -n tonos
kubectl port-forward -n tonos service/tonos-api 8080:80   # http://localhost:8080
```

Para verificarlo:
- `kubectl get pods -n tonos` tiene que mostrar el pod `1/1 Running`.
- `curl http://localhost:8080/api/health` tiene que devolver `{"status":"ok"}`.
- `kubectl create job -n tonos --from=cronjob/tonos-monitor monitor-manual` lanza el monitor sin esperar a la hora en punto. Su salida se lee con `kubectl logs -n tonos job/monitor-manual`.

La ejecución verificada está en [deploy/k8s/VERIFICACION.md](deploy/k8s/VERIFICACION.md).

## Publicación

Publicado: paquete [`tonos` en PyPI](https://pypi.org/project/tonos/) (`pip install tonos`) e imagen [`marinaxiuping15/tonos-app` en Docker Hub](https://hub.docker.com/r/marinaxiuping15/tonos-app) (`docker run --rm -p 7860:7860 marinaxiuping15/tonos-app:0.2.0`).

- **PyPI.** Al subir un tag `v<versión>` que coincida con `pyproject.toml`, `.github/workflows/release.yml` construye el wheel y lo publica con trusted publishing. Requiere configurar antes el proyecto en PyPI con este repositorio, el workflow `release.yml` y el entorno `pypi`. El paquete trae la API, la receta de entrenamiento y el monitor (`tonos-api`, `tonos-monitor`), pero no los modelos.
- **Docker Hub.** La imagen se publica a mano, porque necesita las grabaciones de Tone Perfect, que no están en el repositorio: `docker login`, `docker tag tonos-app:0.2.0 <usuario>/tonos-app:0.2.0` y `docker push <usuario>/tonos-app:0.2.0`. La imagen incluye Tone Perfect, así que su publicación tiene que respetar la licencia CC BY-NC 4.0, con atribución y sin uso comercial.

## Código

Módulos de `src/tonos/`, de los datos a la app:

| Módulo | Qué contiene |
|---|---|
| `data.py` | Índice de Tone Perfect a partir de los nombres de fichero |
| `f0.py` | Recorte de silencios, F0 (pYIN, Praat o CREPE), corrección de octava, semitonos y contorno de longitud fija |
| `features.py`, `splits.py` | Rasgos de F0 para LightGBM; folds por hablante equilibrados por género |
| `align.py`, `aishell3.py`, `utterance_contours.py` | Alineamiento con MMS_FA, sílabas de AISHELL-3, línea base léxica y contornos de una frase |
| `ompal.py` | Particiones oficiales y etiqueta de error de OMPAL |
| `cnn.py`, `context.py` | CNN sobre el contorno y clasificadores con contexto de frase (ventana, BiGRU) |
| `embeddings.py`, `linear_probe.py` | Embeddings congelados de HuBERT por capa y sonda lineal en GPU |
| `error_detector.py` | Detector de errores de tono: una regresión logística por tono esperado, guardada como arrays |
| `calibration.py`, `evaluation.py` | Temperature scaling y métricas; bootstrap por hablantes, también de AUC pareada |
| `resynthesis.py` | Resíntesis con WORLD cambiando solo el F0 |
| `inference.py`, `reference_audio.py` | Tono de una grabación nueva, perfil de voz y voz nativa |
| `lab.py` | La demo «¿Quién corrige?»: cambio de tono y juicio de los cinco jueces |
| `training.py` | Receta del modelo de Practicar: validación por hablante, calibración y artefacto |
| `data_version.py`, `data_checks.py` | Catálogo de hashes de los datos y validación del conjunto de entrenamiento |
| `registry.py` | Registro de versiones, alias, firma y promoción challenger frente a champion |
| `logging_config.py`, `monitoring.py` | Logs JSON y monitor de la inferencia (métricas derivadas y drift) |
| `rate_limit.py`, `api.py` | Límite de peticiones y API FastAPI, capa fina sobre lo anterior |

Los tests (`tests/`) cubren el F0, AISHELL-3, la resíntesis, la evaluación, el detector y la capa HTTP de la API con dobles de los modelos, además de la latencia de `/api/analyze` con el modelo real, el registro y la promoción, el monitor, los datos y un smoke test del entrenamiento. `.github/workflows/ci.yml` es el quality gate de cada push y pull request. En Linux con torch de CPU pasa ruff, los tests con un umbral de cobertura, `pip-audit` sobre `uv.lock` y `detect-secrets`, y compila el frontend. Cualquier paso en rojo deja el run en rojo. El flujo de ramas está en [CONTRIBUTING.md](CONTRIBUTING.md).
