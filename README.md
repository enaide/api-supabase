# api-supabase — Hybrid Search API

API de búsqueda híbrida sobre Supabase: combina búsqueda por texto completo y búsqueda vectorial, fusiona los
rankings con **Reciprocal Rank Fusion (RRF)** y genera los embeddings contra un servidor **Ollama** local.

Laboratorio, 06/2025. Sin licencia declarada.

---

## 1. API

Prefijo: `/api/v1`

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Nombre del servicio, versión y estado |
| `GET` | `/health` | Comprueba Ollama y Supabase por separado y devuelve el tiempo de actividad |
| `POST` | `/search` | Búsqueda híbrida a partir de un texto |
| `GET` | `/search` | La misma búsqueda, con parámetros de consulta |
| `POST` | `/embeddings` | Genera el embedding de un texto |
| `POST` | `/search/by_vector` | Búsqueda con un embedding ya calculado (flujo en dos pasos) |

### Parámetros de búsqueda

| Campo | Tipo | Por defecto | Límites |
|---|---|---|---|
| `query` | str | — | 1–1000 caracteres |
| `limit` | int | 10 | 1–100 |
| `filter` | dict | `{}` | filtro JSONB sobre metadatos |
| `rrf_k` | int | 50 | > 0 |
| `similarity_threshold` | float | 0.0 | 0.0–1.0 |

`POST /search/by_vector` valida además que el vector recibido tenga exactamente 768 dimensiones
(`EXPECTED_EMBEDDING_DIMENSIONS`).

## 2. Flujo

```
POST /search
   │
   ├─ get_embedding(query) ──HTTP──> Ollama /api/embeddings  (modelo nomic-embed-text)
   │                                   reintentos: MAX_RETRIES, espera 2**intento
   ▼
Supabase RPC hybrid_search_v2_with_details(
     query_text, query_embedding, match_count, filter, rrf_k, similarity_threshold)
   ▼
SearchResult(query, results_count, documents, execution_time_seconds, timestamp)
```

El RPC es el que hace la fusión: recupera candidatos por texto y por similitud vectorial y los combina con RRF.
La función **vive en el proyecto de Supabase, no en este repositorio** (ver §6).

## 3. Stack

| Pieza | Valor |
|---|---|
| Framework | FastAPI (factory `create_application()`, `lifespan`) |
| Cliente HTTP | `httpx.AsyncClient` con `REQUEST_TIMEOUT` |
| Almacén | `supabase` (cliente oficial) sobre PostgreSQL, RPC + tabla `documents_n8n` |
| Embeddings | Ollama, modelo `nomic-embed-text` |
| Configuración | `.env` + `python-dotenv` |
| Python | 3.10 |

Dependencias reales (`requirements.txt`): `fastapi`, `uvicorn[standard]`, `supabase`, `httpx`, `pydantic`,
`python-multipart`.

**Nota de reproducibilidad**: `pyproject.toml` declara `dependencies = []` y `uv.lock` solo contiene el
proyecto. La instalación se hace con `requirements.txt`; `uv sync` generaría un entorno vacío.

## 4. Puesta en marcha

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ollama con el modelo de embeddings
ollama pull nomic-embed-text
ollama serve

# API
python run.py                 # usa HOST y PORT de la configuración
# o: uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### Variables de entorno

| Variable | Uso | Por defecto |
|---|---|---|
| `SUPABASE_URL` | URL del proyecto de Supabase | obligatoria |
| `SUPABASE_KEY` | Clave de Supabase | obligatoria |
| `OLLAMA_BASE_URL` | Servidor de embeddings | `http://127.0.0.1:11434` |
| `HOST` | Interfaz de escucha | `0.0.0.0` |
| `PORT` | Puerto | `8001` |
| `RELOAD` | Recarga automática | `false` |
| `CORS_ORIGINS` | Orígenes permitidos, separados por coma | `*` |
| `REQUEST_TIMEOUT` | Timeout de `httpx` (s) | `30.0` |
| `MAX_RETRIES` | Reintentos de embeddings | `3` |
| `LOG_TO_FILE` | Registro a `app.log` | desactivado |

Si faltan `SUPABASE_URL` o `SUPABASE_KEY`, la aplicación no arranca (`ConfigurationError` en el `lifespan`).

### Ejemplo

```bash
curl -X POST http://localhost:8001/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "gestión de expedientes", "limit": 5, "rrf_k": 50}'
```

## 5. Decisiones de diseño

- **Factory de aplicación + `lifespan`**: los clientes (`httpx`, Supabase) se crean al arrancar y se cierran al
  parar; la configuración se valida antes de aceptar tráfico.
- **Embeddings con reintentos y retroceso exponencial**: los errores de red contra Ollama no se propagan al
  cliente como fallo definitivo hasta agotar `MAX_RETRIES`.
- **Fusión en la base de datos**: la RRF se ejecuta en PostgreSQL (RPC) en lugar de traer candidatos y fusionar
  en Python; menos datos en tránsito y una sola consulta por búsqueda.
- **Dos flujos de búsqueda**: `/search` (texto → embedding → búsqueda) y `/search/by_vector` (embedding ya
  calculado), para permitir caché de vectores en el cliente.
- **Estado de salud granular**: `/health` informa por separado de Ollama y Supabase, más la versión y el uptime.
- **Errores tipados**: `EmbeddingError`, `HybridSearchError` y `ConfigurationError`, con un manejador general
  que incluye un `request_id` de 4 bytes en los registros.

## 6. Limitaciones

- **La función RPC no está en el repositorio**: `hybrid_search_v2_with_details` debe existir en el proyecto de
  Supabase. Sin su definición SQL, el repositorio no es reproducible de extremo a extremo.
- **Se asume el esquema**: tabla `documents_n8n` y metadatos en JSONB. No hay migraciones ni DDL versionado.
- **`pyproject.toml` y `uv.lock` no reflejan el stack**: solo `requirements.txt` es fiable.
- **Cliente de Supabase síncrono** invocado desde handlers `async`: bajo concurrencia alta bloquea el bucle de
  eventos. Requiere `run_in_threadpool` o un cliente asíncrono.
- **Sin autenticación** y CORS abierto por defecto (`*`).
- Sin pruebas automatizadas ni integración continua.
- `app_pegacy/` es la versión anterior monolítica (un solo `main.py`, puerto 8000 por defecto); se conserva como
  referencia del refactor, no se ejecuta.

## 7. Estructura

```
.
├── run.py                      arranque con Uvicorn
├── app/
│   ├── main.py                 factory, lifespan, CORS, middleware, /api/v1
│   ├── api/endpoints.py        rutas
│   ├── core/config.py          Settings desde .env
│   ├── core/services.py        embeddings, búsqueda híbrida, búsqueda por vector
│   ├── models/schemas.py       Pydantic
│   └── exceptions/             errores propios y manejador global
├── app_pegacy/                 versión monolítica anterior
├── requirements.txt            dependencias reales
└── pyproject.toml, uv.lock     sin dependencias declaradas
```

## 8. Trabajo pendiente

1. Incluir el DDL del RPC y del esquema (migraciones) en el repositorio.
2. Declarar las dependencias en `pyproject.toml` y regenerar el lock.
3. Migrar a cliente asíncrono de Supabase o aislar las llamadas bloqueantes.
4. Añadir autenticación y restringir CORS.
5. Pruebas de los servicios con Supabase y Ollama simulados.
