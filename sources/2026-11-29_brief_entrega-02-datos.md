Fuente: Evolve_Proyecto_Entrega_02_Datos_y_Preparacion.pdf (enunciado del Máster Data Science e IA, Evolve, edición abril 2026)
Fecha: recibido el 2026-11-29 (el PDF no lleva fecha)
Nota: según la usuaria (2026-11-29), las entregas parciales son orientativas y solo se evalúa la exposición oral.

# PROYECTO FINAL - ENTREGA 02: Datos y preparación

De la idea de producto a unos datos reales, trazables y utilizables

## Objetivo

Demostrar que la idea de producto puede construirse con datos reales y dejar preparado un conjunto de datos suficientemente limpio y estructurado para comenzar la fase de Machine Learning.

## 1. Qué datos necesita vuestro producto

Explicad brevemente qué información necesita la solución para funcionar: qué representa una observación, qué datos son imprescindibles y cuáles serían solo deseables, y qué granularidad o histórico necesitáis. No hace falta hacer un inventario exhaustivo.

## 2. Fuentes reales y viabilidad

Identificad las fuentes que vais a utilizar (API, open data, dataset, scraping, datos propios, etc.) e indicad cómo se accede a ellas. Comentad de forma breve cobertura, actualización, estabilidad y una alternativa razonable si una fuente clave no estuviera disponible.

## 3. Uso, privacidad y datos personales

Indicad las condiciones o licencia de uso cuando sean relevantes. Si existen datos personales, explicad por qué son necesarios y cómo aplicaríais minimización. Evitad recopilar información que no aporte valor al producto.

## 4. Del dato bruto al dato utilizable

Mostrad de forma sencilla vuestro flujo Bronze/Raw -> Silver -> Gold. No se pide construir una plataforma de ingeniería de datos: basta con que el proceso sea claro y reproducible.

| Capa | Qué esperamos |
|---|---|
| Bronze / Raw | Una muestra real o mecanismo reproducible de adquisición, conservando el dato tal como llega de la fuente. |
| Silver | Las transformaciones necesarias: tipos, nulos, duplicados, formatos, unidades, inconsistencias, joins u otras limpiezas que vuestro caso necesite. |
| Gold | El dataset o estructura que consumirá la siguiente fase. Debe quedar claro qué significa cada fila, cuáles son las columnas principales y para qué se utilizará. |

## 5. Riesgos y limitaciones

Cerrad con 3-5 líneas: qué dato importante os falta, qué sesgo o limitación relevante veis y qué haríais si una fuente principal dejase de estar disponible.

## Qué debe quedar en el repositorio

| Elemento | Mínimo requerido |
|---|---|
| Documento | docs/entregas/02_datos_y_preparacion.md con los cinco apartados anteriores. |
| Datos | Una muestra pequeña, referencia o instrucciones de acceso. No subáis datasets grandes ni datos personales innecesarios al repositorio. |
| Código | Un script o notebook ordenado que permita entender y reproducir las transformaciones principales hasta el dataset final. |

## Criterio de salida

Otra persona debería poder entender de dónde salen vuestros datos, qué transformaciones principales habéis hecho y qué significa el Gold que utilizaréis después. No tenéis que entrenar todavía ningún modelo.

Alcance: ejercicio pensado para dos semanas. Priorizad un flujo pequeño que funcione y esté bien explicado frente a una solución técnicamente sobredimensionada.
