# Model card: CNN de Practicar (`registry/v1/model.pt`, champion)

## Uso previsto

Clasifica el tono (1 a 4) de una sílaba aislada del mandarín grabada por un alumno en la pestaña Practicar y en Jugar. La app muestra su veredicto junto a la curva de tono del usuario frente a la objetivo. Es una ayuda para practicar, no una evaluación de pronunciación: no está pensado para calificar a alumnos ni para habla continua.

## Modelo

- **Arquitectura:** CNN 1D (`tonos.cnn.ContourCNN`): tres bloques conv + BatchNorm + pooling y una capa lineal sobre el mapa aplanado.
- **Entrada:** el F0 de la grabación (Praat), corregido de saltos de octava con el perfil de voz del usuario, en semitonos respecto a su tono medio y remuestreado a 64 puntos. La red recibe el contorno y su derivada, con forma `(N, 2, 64)` en `float32`.
- **Salida:** probabilidades de los tonos `[1, 2, 3, 4]` calibradas con temperature scaling (T = 1,283).
- **Artefacto:** diccionario de `torch.save` que se carga con `weights_only=True`. Contiene `state_dict`, `n_points`, `tones`, `f0_method`, `temperature`, `target_contours` (el contorno medio de cada tono) y `training` (hiperparámetros, semilla, número de muestras y hablantes).
- **Generado por:** `scripts/25_entrenar_cnn_final.py --method praat`. La temperatura sale de `scripts/22_calibrar_toneperfect.py`. Se registró con `scripts/51_registrar_modelo.py importar`; las versiones nuevas se entrenan con `51 entrenar`.

## Datos de entrenamiento

Tone Perfect (MSU Libraries, CC BY-NC 4.0): 9.839 sílabas aisladas leídas por 6 hablantes nativos (FV1-3, MV1-3), 410 sílabas × 4 tonos con un 25 % por tono. Falta `jiao1_FV3`. El modelo final se entrena con todos los hablantes: 40 épocas, batch 128, lr 0,003, weight decay 0,001 y semilla 0. No usa la duración, porque es un atajo que no se transfiere entre hablantes (con ella, el 34 % de los T3 de MV1 sale como T4).

## Métricas

| Evaluación | Resultado | Fuente |
|---|---|---|
| Tone Perfect, hablante no visto (6 folds, uno por hablante) | accuracy 0,988 (media por hablante 0,988 ± 0,012; peor MV1 0,963) | `scripts/23` |
| Calibración out-of-fold | ECE 0,0042 → 0,0012 con T = 1,283 | `scripts/22` |
| AISHELL-3, habla continua leída (fuera de dominio) | accuracy 0,566, ECE 0,32 | `scripts/29` |
| OMPAL, errores reales de 46 alumnos en habla continua | AUC 0,780; detecta el 39 % de los errores con un 10 % de falsas alarmas | `scripts/49` |

La cifra de OMPAL es solo una cota: el modelo se aplica a sílabas cortadas de frases y no a sílabas aisladas como en Practicar.

## Limitaciones

- Solo se ha entrenado con habla de laboratorio de 6 nativos. No se ha evaluado con hispanohablantes, que son el público de la app.
- Fuera de las sílabas aisladas cae mucho: 0,566 en AISHELL-3 y además mal calibrado.
- Depende de que el perfil de voz (calibración con *ma* en los cuatro tonos) sea correcto. Un perfil malo desplaza el contorno y cambia el veredicto.
- La temperatura se calibró con los modelos de cada fold y se aplica al modelo final, entrenado con más datos. Es una aproximación.
- La licencia CC BY-NC de Tone Perfect impide el uso comercial del modelo.

## Versiones

Las versiones viven en `models/registry/` (README, «Ciclo del modelo»). Cada una registra el hash de sus datos de entrenamiento, que está en `data/catalog.json`, sus métricas, la firma y el baseline de monitorización.

| Versión | Alias | Accuracy con hablante no visto | Peor hablante | Descripción |
|---|---|---|---|---|
| 1 | `baseline`, `champion` | 0,9877 | 0,9628 (MV1) | El modelo de esta ficha, entrenado el 2026-11-17 |
| 2 | `challenger` | 0,9854 | 0,9530 (MV1) | Misma receta con la semilla 1. No se promovió: queda por debajo de la v1 |

## Monitorización y reentrenamiento

En producción, `tonos-monitor` compara la confianza y los tonos predichos con el baseline out-of-fold de la versión servida, y alerta si el PSI pasa de 0,25. Una alerta de confianza mantenida indica audio fuera de dominio, que es el fallo conocido del modelo. En ese caso se reentrena con datos nuevos etiquetados, se registra la candidata y se promueve solo si supera el criterio de `scripts/52_promover_modelo.py`.
