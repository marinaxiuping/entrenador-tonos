# Cómo contribuir

## Flujo de ramas

`main` es la rama estable: lo que hay en ella pasa el CI y es lo que se despliega en el Space.

1. Crea una rama desde `main` con un prefijo según el tipo de cambio: `feature/`, `fix/`, `docs/` o `experimento/`.
2. Haz commits pequeños con mensajes en español que digan qué cambia y por qué.
3. Abre un pull request contra `main`. El CI (`.github/workflows/ci.yml`) tiene que quedar en verde antes de fusionar.
4. Fusiona con *squash* y borra la rama.

## Antes de abrir el pull request

```powershell
uv sync
uv run ruff check .
uv run pytest --cov          # falla si la cobertura baja del umbral de pyproject.toml
cd frontend; npm ci; npm run build; cd ..
```

El CI ejecuta además `pip-audit` sobre `uv.lock` y `detect-secrets` sobre los ficheros versionados. Si `detect-secrets` marca un falso positivo, añade `# pragma: allowlist secret` en esa línea. Si `pip-audit` encuentra una vulnerabilidad que no se puede corregir, documenta el motivo en `.claude/context/decisions.md` antes de ignorarla en el workflow.

## Experimentos

- Cada experimento es un script numerado en `scripts/` que lee de `data/` y escribe en `outputs/`. No renumeres los existentes: los huecos están documentados.
- Si cambia un resultado que cita la app o un notebook, regenera `scripts/36_exportar_resultados.py` y el notebook afectado (ver README).
- Un modelo nuevo para la app se registra con `scripts/51_registrar_modelo.py entrenar` y se promueve con `scripts/52_promover_modelo.py`. No edites ni sustituyas a mano los ficheros de `models/registry/`: la API comprueba sus hashes.
- Las decisiones técnicas van en `.claude/context/decisions.md`, con fecha y motivo.

## Datos y secretos

No subas datos de los corpus (`data/` está ignorada), grabaciones de usuarios ni el fichero `.env`. Los nuevos parámetros de configuración se documentan en `.env.example`.
