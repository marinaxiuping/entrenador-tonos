# data/

Los datos no se versionan: solo este fichero. Los corpus se descargan a mano o con los scripts, y lo demás lo generan los scripts. El origen, el uso y la licencia de cada corpus están en la tabla «Datos» del README de la raíz.

| Carpeta | Contenido | Quién la llena |
|---|---|---|
| `raw/toneperfect/` | Tone Perfect: mp3 + xml de metadatos | Descarga manual desde tone.lib.msu.edu |
| `raw/aishell3/` | AISHELL-3, 40 hablantes | `scripts/10_descargar_aishell3.py` |
| `raw/ompal/OMPAL-corpus-main/` | OMPAL | Clonar el repositorio del corpus |
| `aishell3_hablantes.txt` | Hablantes elegidos de AISHELL-3 | `scripts/09_seleccionar_hablantes.py` |
| `interim/`, `processed/` | Contornos de F0, rasgos y embeddings intermedios | Scripts de cada peldaño |
