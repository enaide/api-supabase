# app/main.py
import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import httpx
from supabase import create_client

from app.core.config import settings
from app.core.services import app_clients
from app.api.endpoints import router as api_router
from app.exceptions.handlers import general_exception_handler, generate_request_id
from app.exceptions.custom_exceptions import ConfigurationError

# Configuración básica de logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀 Iniciando {settings.PROJECT_NAME} v{settings.APP_VERSION}")
    app.state.start_time = datetime.now()
    
    if not settings.SUPABASE_URL or not settings.SUPABASE_KEY:
        raise ConfigurationError("Configuración de Supabase incompleta.")
    
    app_clients["httpx_client"] = httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT)
    try:
        app_clients["supabase_client"] = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
        logger.info("✅ Cliente de Supabase inicializado.")
    except Exception as e:
        raise ConfigurationError(f"No se pudo conectar a Supabase: {e}")
    
    yield
    
    logger.info(f"🛑 Deteniendo {settings.PROJECT_NAME}...")
    await app_clients["httpx_client"].aclose()
    logger.info("🔌 Cliente HTTPX cerrado.")

def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests_middleware(request: Request, call_next):
        request.state.request_id = generate_request_id()
        start_time = datetime.now()
        logger.info(f"[{request.state.request_id}] -> Request: {request.method} {request.url.path}")
        response = await call_next(request)
        process_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"[{request.state.request_id}] <- Response: {response.status_code} - Time: {process_time:.3f}s")
        return response

    app.add_exception_handler(Exception, general_exception_handler)
    app.include_router(api_router, prefix="/api/v1")

    return app

app = create_application()