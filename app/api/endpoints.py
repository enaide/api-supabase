# app/api/endpoints.py
from fastapi import APIRouter, HTTPException, status, Request
from pydantic import ValidationError
from datetime import datetime

from app.core import services
from app.models.schemas import (
    SearchRequest, SearchResult, HealthCheck,
    EmbeddingRequest, EmbeddingResponse, SearchByVectorRequest
)
from app.exceptions.custom_exceptions import EmbeddingError, HybridSearchError, ConfigurationError
from app.core.config import settings

router = APIRouter()

@router.get("/", tags=["General"], summary="Información básica de la API")
async def root():
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.APP_VERSION,
        "status": "running"
    }

@router.get("/health", response_model=HealthCheck, tags=["General"], summary="Verificación de salud")
async def health_check(request: Request):
    checks = {"ollama": False, "supabase": False}
    try:
        response = await services.app_clients["httpx_client"].get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        checks["ollama"] = response.is_success
    except Exception: 
        pass
    
    try:
        if services.app_clients.get("supabase_client"):
            services.app_clients["supabase_client"].table('documents_n8n').select('id', count='exact').limit(0).execute()
            checks["supabase"] = True
    except Exception: 
        pass
    
    app_start_time = request.app.state.start_time
    uptime = (datetime.now() - app_start_time).total_seconds()
    
    return HealthCheck(
        healthy=all(checks.values()),
        checks=checks,
        timestamp=datetime.now().timestamp(),
        version=settings.APP_VERSION,
        uptime_seconds=round(uptime, 2)
    )

# --- Endpoints de Búsqueda (Flujo Simple) ---
@router.post("/search", response_model=SearchResult, tags=["Búsqueda"], summary="Realizar búsqueda híbrida (POST)")
async def search_endpoint(request: SearchRequest):
    try:
        return await services.search_documents(
            query=request.query,
            limit=request.limit,
            filter=request.filter,
            rrf_k=request.rrf_k,
            similarity_threshold=request.similarity_threshold
        )
    except (EmbeddingError, HybridSearchError, ConfigurationError) as e:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        if isinstance(e, EmbeddingError):
            status_code = status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=status_code, detail=str(e))
    except Exception:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Un error inesperado ocurrió durante la búsqueda.")

@router.get("/search", response_model=SearchResult, tags=["Búsqueda"], summary="Realizar búsqueda híbrida (GET)")
async def search_get_endpoint(query: str, limit: int = 10):
    try:
        request_model = SearchRequest(query=query, limit=limit)
        return await search_endpoint(request_model)
    except ValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=e.errors())
    

# --- NUEVOS ENDPOINTS PARA EL FLUJO DESACOPLADO ---
@router.post("/embeddings", response_model=EmbeddingResponse, tags=["Búsqueda Avanzada"], summary="Generar un embedding a partir de texto")
async def create_embedding_endpoint(request: EmbeddingRequest):
    """Paso 1: Toma un texto y devuelve su representación vectorial (embedding)."""
    try:
        embedding_vector = await services.get_embedding(request.text, request.model)
        return EmbeddingResponse(
            text=request.text,
            model=request.model,
            embedding=embedding_vector,
            dimensions=len(embedding_vector)
        )
    except EmbeddingError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Error inesperado al generar el embedding: {e}")
    
@router.post("/search/by_vector", response_model=SearchResult, tags=["Búsqueda Avanzada"], summary="Realizar búsqueda con un embedding pre-calculado")
async def search_by_vector_endpoint(request: SearchByVectorRequest):
    """Paso 2: Ejecuta una búsqueda híbrida utilizando un vector proporcionado directamente."""
    if len(request.embedding) != settings.EXPECTED_EMBEDDING_DIMENSIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"El vector de embedding debe tener {settings.EXPECTED_EMBEDDING_DIMENSIONS} dimensiones, pero se recibieron {len(request.embedding)}."
        )
    try:
        return await services.search_documents_by_embedding(request)
    except (HybridSearchError, ConfigurationError) as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Error inesperado durante la búsqueda por vector: {e}")