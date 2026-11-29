# Progreso

El detalle de cada paso está en los notebooks (`01` Tone Perfect, `02` escalera de dominio, OMPAL y tesis) y en la memoria (`docs/memoria/memoria.pdf`). Las decisiones con fecha y motivo, en `decisions.md`.

## Estado (2026-11-22): listo para entregar
- Experimentos cerrados: peldaño 0 (Tone Perfect), peldaño 1 (AISHELL-3, contexto, léxico, contrafactuales, 3 semillas) y peldaño 2 (OMPAL: jueces, profesores, AUC pareada, umbral, detector, cota del juez de Practicar). Scripts 01-49.
- Tesis (en `decisions.md`, notebook 02 sección 9, Resultados y memoria): cómo se evalúa a un juez decide cuál parece mejor; solo los errores reales miden lo que la app necesita.
- App: Practicar, Jugar, «¿Quién corrige?» (5 jueces, el detector entrenado con OMPAL incluido) y Resultados. Local, imagen Docker y Space de Hugging Face con ZeroGPU (`Eskarcho/entrenador-tonos`), funcionando.
- Memoria: `docs/memoria/` (HTML → PDF con Edge, 20 páginas, figuras de `figuras.py`, capturas de `capturas.py`, referencias verificadas en `sources/`).
- Calidad: 47 tests, CI en `.github/workflows/ci.yml`, pasa en GitHub (2026-11-22). Acciones subidas a versiones con Node 24 (checkout v5, setup-node v5, setup-python v6).

## Sesión del 2026-11-22 (resumen)
Modo juego añadido (pilar D): primero «seguir la curva» con YIN en el navegador (commit `a71b2ae`), sustituido por «Las habitaciones» juzgado por el modelo de Practicar, con estética de casa china tradicional. Arreglado el arranque del Space en ZeroGPU (aviso `zerogpu_startup` en `deploy/hf_space/app.py`). Memoria actualizada (20 páginas). CI en verde en GitHub con acciones en Node 24. Space actualizado con la última versión del juego. Todo commiteado y subido salvo esta nota de estado.

## Cifras clave
- Tone Perfect (hablante no visto): LightGBM 0,983 · CNN 0,988 · HuBERT 0,990. CNN calibrada (T 1,28) en la app.
- AISHELL-3: modelo de la app 0,566 · CNN en dominio 0,768 · frase 0,833 · HuBERT 0,966 · léxico sin audio 0,934.
- Contrafactual de cambio de tono (`34`): detecta CNN 0,675 · frase 0,598 · HuBERT 0,310.
- OMPAL (17.001 sílabas, 46 alumnos): AUC CNN 0,831 · frase 0,830 · HuBERT 0,859 (HuBERT − CNN +0,028 [0,016; 0,040]). Al 10 % de falsa alarma: 0,52 / 0,49 / 0,53; detector entrenado con alumnos 0,68 (gana en las 5 particiones). Juez de Practicar en habla continua: AUC 0,780 (solo cota).

## Pendiente
- Rediseño visual «estudio oscuro» (2026-11-29): `frontend/src/styles.css` reescrito, un color por tono (clase `tone-N`). Subido al Space el 2026-11-29 (sirve el CSS nuevo); sin commit en git. Las capturas de la memoria (`docs/memoria/figuras/app_*.jpg`) siguen con el diseño anterior.
- **Siguiente sesión: preparar la presentación del TFM.** Antes de empezar, preguntar a la usuaria duración, formato (deck en claude.ai o .pptx), si hará demo en directo y ante quién (tribunal o presentación interna). Ideas previstas en «Avisos» (última línea).
- Juego «Las habitaciones» (2026-11-22): sustituye al de seguir la curva (ese está en el commit `a71b2ae`). Juzga el modelo de Practicar (`/api/analyze`); probado de punta a punta con voces de Tone Perfect como micrófono simulado (a3 abre la buena, a1 cae en la trampa del T1, a2 no abre ninguna y, desde el cambio de regla, también quita vida). Memoria actualizada (sección 9, figura 7, tabla de decisiones, límites, resumen; 20 páginas). Estética de casa china tradicional añadida después y subida al Space. Space: arreglado el arranque en ZeroGPU. Probado por la usuaria con micrófono real: funciona.
- Repo en GitHub (`origin`), CI en verde. Nada pendiente para la entrega del proyecto final, el 2026-12-09. Solo se evalúa la exposición oral (confirmado el 2026-11-29): no piden memoria ni documentos largos, y las entregas parciales de `pdfs/` son solo orientativas. La memoria existente queda como material de apoyo.

Hecho el 2026-11-22 (según la usuaria): Space público comprobado sin sesión, memoria revisada, app probada con micrófono en Chrome, Firefox y Safari.

## Fuera de alcance (declarado en la memoria)
Hispanohablantes (camino crítico original, no se pudo grabar), motor adaptativo (E), evaluación perceptiva de la voz corregida, consejo de Practicar sin probar con alumnos, ajuste fino de HuBERT y entrenar con errores fabricados midiendo en OMPAL.

## Para retomar
```powershell
copy .env.example .env   # si no existe
cd frontend; npm ci; npm run build; cd ..
uv run --env-file .env uvicorn tonos.api:app --port 8000   # http://localhost:8000
uv run pytest
```
Orden completo de los scripts en el README. Si cambian resultados: regenerar el notebook 02 (`38` + nbconvert), `36` (Resultados), `docs/memoria/figuras.py` y revisar las cifras citadas en la memoria. Para `print` con hanzi en consola: `PYTHONIOENCODING=utf-8`.

## Avisos
- Las tasas de la demo (`48`) no son una evaluación: siguen por encima de `34` (CNN 0,88 frente a 0,675) por una causa no identificada (descartados el criterio de frases y los hablantes). Citar solo `34`.
- Supuesto sin verificar en `43`: la posición del voto en el JSON de OMPAL es siempre el mismo anotador.
- El entrenamiento del detector usa parámetros de scikit-learn 1.9 (`use_legacy_attributes`); en el Space (Python 3.10, scikit-learn 1.7) solo se infiere, así que no afecta.
- `npm audit`: ReDoS en picomatch (herramienta de build de Vite), sin arreglo salvo bajar a Vite 6. No llega al navegador.
- Presentación interna prevista: abrir con la demo «¿Quién corrige?» y la tabla que se invierte; llevar respondido falta de hispanohablantes, ajuste fino frente a aumentación contrafactual, errores sintéticos frente a reales y licencia CC BY-NC de Tone Perfect, y privacidad (voces de los corpus identificadas solo por código; la API no guarda las grabaciones).
