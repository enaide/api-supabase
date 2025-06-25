# main.py
import os
import httpx
import asyncio
import logging
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
from dotenv import load_dotenv
import uvicorn
from pydantic import ValidationError

# Importar modelos y excepciones desde el archivo models.py
from models import (
    SearchRequest, SearchResult, HealthCheck, ErrorResponse,
    EmbeddingError, HybridSearchError, ConfigurationError
)

# --- Configuración Inicial ---

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log') if os.getenv('LOG_TO_FILE') else logging.NullHandler()
    ]
)
logger = logging.getLogger(__name__)

# Cargar variables de entorno desde un archivo .env
load_dotenv()

# Configuración de entorno con valores por defecto robustos
SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_SERVICE_ROLE_KEY = os.getenv('SUPABASE_SERVICE_ROLE_KEY')
OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
REQUEST_TIMEOUT = float(os.getenv('REQUEST_TIMEOUT', '30.0'))
MAX_RETRIES = int(os.getenv('MAX_RETRIES', '3'))
PORT = int(os.getenv('PORT', '8000'))
HOST = os.getenv('HOST', '0.0.0.0')
CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')

# Variables globales de la aplicación
app_start_time = datetime.now()
app_clients: Dict[str, Any] = {}

# --- Gestión del Ciclo de Vida de la Aplicación ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona los recursos de la aplicación (clientes, conexiones) durante su vida."""
    # --- Fase de Arranque (Startup) ---
    logger.info("🚀 Iniciando Hybrid Search API v2.1")
    
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        logger.error("❌ Variables de entorno de Supabase (SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY) son requeridas.")
        raise ConfigurationError("Configuración de Supabase incompleta. Revisa las variables de entorno.")
    
    # Crear clientes reutilizables para toda la aplicación
    app_clients["httpx_client"] = httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
    try:
        app_clients["supabase_client"] = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
        logger.info("✅ Cliente de Supabase inicializado.")
    except Exception as e:
        logger.error(f"❌ Error al inicializar el cliente de Supabase: {e}")
        raise ConfigurationError(f"No se pudo conectar a Supabase: {e}")
    
    # Verificar conexión con Ollama al arrancar
    try:
        client: httpx.AsyncClient = app_clients["httpx_client"]
        response = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        response.raise_for_status()
        logger.info("✅ Conexión con Ollama verificada.")
    except Exception as e:
        logger.warning(f"⚠️ No se pudo verificar la conexión con Ollama: {e}. El servicio podría no funcionar.")
    
    yield  # La aplicación está lista para recibir peticiones
    
    # --- Fase de Apagado (Shutdown) ---
    logger.info("🛑 Deteniendo Hybrid Search API...")
    await app_clients["httpx_client"].aclose()
    logger.info("🔌 Cliente HTTPX cerrado correctamente.")
    # El cliente de Supabase no requiere un cierre explícito
    logger.info("🛑 Hybrid Search API detenida.")

# --- Inicialización de FastAPI ---

app = FastAPI(
    title="Hybrid Search API",
    description="API de búsqueda híbrida moderna usando Supabase y embeddings de Ollama.",
    version="2.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# --- Middlewares ---

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True, # Necesario si el frontend envía cookies o tokens de autorización
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests_middleware(request: Request, call_next):
    """Middleware para registrar cada petición y su respuesta."""
    request_id = generate_request_id()
    # Guardar el ID en el estado de la petición para que otros lo puedan usar
    request.state.request_id = request_id
    
    start_time = datetime.now()
    logger.info(f"[{request_id}] -> Request: {request.method} {request.url.path} - IP: {request.client.host}")
    
    response = await call_next(request)
    
    process_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"[{request_id}] <- Response: {response.status_code} - Time: {process_time:.3f}s")
    
    return response

# --- Funciones de Utilidad ---

def generate_request_id() -> str:
    """Genera un ID único para cada petición para facilitar el seguimiento en los logs."""
    return f"req_{os.urandom(4).hex()}"

# --- Lógica de Negocio (Core) ---

async def get_embedding(text: str, model: str = "nomic-embed-text") -> list[float]:
    """Genera un embedding usando Ollama, con reintentos y backoff exponencial."""
    url = f"{OLLAMA_BASE_URL}/api/embeddings"
    payload = {"model": model, "prompt": text}
    client: httpx.AsyncClient = app_clients["httpx_client"]
    
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            embedding = result.get("embedding")
            if not embedding:
                raise EmbeddingError("Respuesta vacía o sin embedding del servidor de Ollama")
            return embedding
        except httpx.TimeoutException:
            logger.warning(f"Timeout en intento {attempt + 1}/{MAX_RETRIES} para generar embedding")
            if attempt == MAX_RETRIES - 1:
                raise EmbeddingError("Timeout final al generar embedding tras varios reintentos")
        except httpx.HTTPStatusError as e:
            logger.error(f"Error HTTP {e.response.status_code} desde Ollama: {e.response.text}")
            raise EmbeddingError(f"Error del servidor de embeddings: HTTP {e.response.status_code}")
        except httpx.RequestError as e:
            logger.warning(f"Error de conexión con Ollama en intento {attempt + 1}/{MAX_RETRIES}: {e}")
            if attempt == MAX_RETRIES - 1:
                raise EmbeddingError("Error de conexión con Ollama tras varios reintentos")
        
        if attempt < MAX_RETRIES - 1:
            await asyncio.sleep(2 ** attempt)
    
    raise EmbeddingError("No se pudo generar el embedding después de todos los reintentos")

async def hybrid_search(query: str, match_count: int) -> list[dict]:
    """Ejecuta la búsqueda híbrida en Supabase. Lanza excepciones en caso de error."""
    supabase: Client = app_clients.get("supabase_client")
    if not supabase:
        raise ConfigurationError("Servicio no disponible: la conexión con Supabase no está configurada.")
    
    try:
        query_embedding = await get_embedding(query)
        result = supabase.rpc('hybrid_search', {
            'query_text': query,
            'query_embedding': query_embedding,
            'match_count': match_count
        }).execute()
        return result.data if result.data else []
    except Exception as e:
        logger.error(f"Error inesperado en la búsqueda de Supabase: {e}", exc_info=True)
        raise HybridSearchError(f"Error en la base de datos durante la búsqueda: {str(e)}")

async def search_documents(query: str, limit: int) -> SearchResult:
    """Orquesta la búsqueda y empaqueta el resultado exitoso."""
    start_time = asyncio.get_event_loop().time()
    documents = await hybrid_search(query, limit)
    execution_time = round(asyncio.get_event_loop().time() - start_time, 3)
    
    return SearchResult(
        query=query,
        results_count=len(documents),
        documents=documents,
        execution_time_seconds=execution_time,
        timestamp=start_time
    )

# --- Endpoints de la API ---

@app.get("/", response_model=Dict[str, Any], tags=["General"])
async def root():
    """Endpoint raíz que proporciona información básica de la API."""
    return {
        "service": "Hybrid Search API",
        "version": app.version,
        "status": "running",
        "uptime_seconds": round((datetime.now() - app_start_time).total_seconds(), 2),
        "docs_url": app.docs_url,
        "health_url": "/health"
    }

@app.get("/health", response_model=HealthCheck, tags=["General"])
async def health_check():
    """Verifica la salud del servicio y sus dependencias (Ollama, Supabase)."""
    checks = {"ollama": False, "supabase": False}
    
    try:
        response = await app_clients["httpx_client"].get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        checks["ollama"] = response.is_success
    except Exception:
        pass
    
    try:
        if app_clients.get("supabase_client"):
            app_clients["supabase_client"].table('documents_n8n').select('id', count='exact').limit(0).execute()
            checks["supabase"] = True
    except Exception:
        pass
    
    return HealthCheck(
        healthy=all(checks.values()),
        checks=checks,
        timestamp=datetime.now().timestamp(),
        version=app.version,
        uptime_seconds=round((datetime.now() - app_start_time).total_seconds(), 2)
    )

@app.post("/search", response_model=SearchResult, tags=["Búsqueda"])
async def search_endpoint(request: SearchRequest):
    """Endpoint principal para realizar una búsqueda híbrida."""
    try:
        return await search_documents(request.query, request.limit)
    except (EmbeddingError, HybridSearchError, ConfigurationError) as e:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        if isinstance(e, EmbeddingError):
            status_code = status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=status_code, detail=str(e))
    except Exception:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Un error inesperado ocurrió durante la búsqueda.")

@app.get("/search", response_model=SearchResult, tags=["Búsqueda"])
async def search_get_endpoint(query: str, limit: int = 10):
    """Endpoint GET para búsquedas simples, validado por el modelo Pydantic."""
    try:
        request_model = SearchRequest(query=query, limit=limit)
        return await search_endpoint(request_model)
    except ValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=e.errors())

# --- Manejadores de Excepciones Globales ---

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Manejador para todas las excepciones no capturadas, evitando fugas de detalles internos."""
    request_id = getattr(request.state, 'request_id', generate_request_id())
    logger.error(f"[{request_id}] Error no manejado en {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Error interno del servidor.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            timestamp=datetime.now().isoformat(),
            request_id=request_id
        ).model_dump()
    )

# --- Ejecución del Servidor ---

def run_server():
    """Configura y ejecuta el servidor Uvicorn."""
    config = uvicorn.Config(
        "main:app",
        host=HOST,
        port=PORT,
        reload=os.getenv('RELOAD', 'false').lower() == 'true',
        log_level="info",
        access_log=False, # El middleware de logging ya se encarga de esto
        server_header=False,
        date_header=False
    )
    server = uvicorn.Server(config)
    server.run()

if __name__ == "__main__":
    run_server()