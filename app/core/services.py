# app/core/services.py
import httpx
import asyncio
import logging
from typing import Dict, Any

from supabase import Client
from app.core.config import settings
from app.exceptions.custom_exceptions import EmbeddingError, HybridSearchError, ConfigurationError
from app.models.schemas import SearchResult, SearchByVectorRequest

logger = logging.getLogger(__name__)
app_clients: Dict[str, Any] = {}

async def get_embedding(text: str, model: str = "nomic-embed-text") -> list[float]:
    # ... (código sin cambios)
    url = f"{settings.OLLAMA_BASE_URL}/api/embeddings"
    payload = {"model": model, "prompt": text}
    client: httpx.AsyncClient = app_clients["httpx_client"]
    
    for attempt in range(settings.MAX_RETRIES):
        try:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            embedding = result.get("embedding")
            if not embedding:
                raise EmbeddingError("Respuesta vacía o sin embedding del servidor de Ollama")
            return embedding
        except httpx.TimeoutException:
            logger.warning(f"Timeout en intento {attempt + 1}/{settings.MAX_RETRIES} para generar embedding")
            if attempt == settings.MAX_RETRIES - 1:
                raise EmbeddingError("Timeout final al generar embedding tras varios reintentos")
        except httpx.HTTPStatusError as e:
            logger.error(f"Error HTTP {e.response.status_code} desde Ollama: {e.response.text}")
            raise EmbeddingError(f"Error del servidor de embeddings: HTTP {e.response.status_code}")
        except httpx.RequestError as e:
            logger.warning(f"Error de conexión con Ollama en intento {attempt + 1}/{settings.MAX_RETRIES}: {e}")
            if attempt == settings.MAX_RETRIES - 1:
                raise EmbeddingError("Error de conexión con Ollama tras varios reintentos")
        
        if attempt < settings.MAX_RETRIES - 1:
            await asyncio.sleep(2 ** attempt)
    
    raise EmbeddingError("No se pudo generar el embedding después de todos los reintentos")

async def hybrid_search(query: str, match_count: int, filter: dict, rrf_k: int, similarity_threshold: float) -> list[dict]:
    # ... (código sin cambios, solo usa la función RPC v2)
    supabase: Client = app_clients.get("supabase_client")
    if not supabase:
        raise ConfigurationError("Servicio no disponible: la conexión con Supabase no está configurada.")
    
    try:
        query_embedding = await get_embedding(query)
        rpc_params = {
            'query_text': query,
            'query_embedding': query_embedding,
            'match_count': match_count,
            'filter': filter,
            'rrf_k': rrf_k,
            'similarity_threshold': similarity_threshold
        }
        result = supabase.rpc('hybrid_search_v2_with_details', rpc_params).execute()
        return result.data if result.data else []
    except Exception as e:
        logger.error(f"Error inesperado en la búsqueda de Supabase: {e}", exc_info=True)
        raise HybridSearchError(f"Error en la base de datos durante la búsqueda: {str(e)}")

async def search_documents(query: str, limit: int, filter: dict, rrf_k: int, similarity_threshold: float) -> SearchResult:
    # ... (código sin cambios)
    start_time = asyncio.get_event_loop().time()
    documents = await hybrid_search(query, limit, filter, rrf_k, similarity_threshold)
    execution_time = round(asyncio.get_event_loop().time() - start_time, 3)
    return SearchResult(
        query=query,
        results_count=len(documents),
        documents=documents,
        execution_time_seconds=execution_time,
        timestamp=start_time
    )

# --- NUEVA FUNCIÓN DE SERVICIO PARA BÚSQUEDA POR VECTOR ---
async def search_documents_by_embedding(request: SearchByVectorRequest) -> SearchResult:
    """Orquesta una búsqueda híbrida usando un embedding pre-calculado."""
    start_time = asyncio.get_event_loop().time()
    supabase: Client = app_clients.get("supabase_client")
    if not supabase:
        raise ConfigurationError("Servicio no disponible: la conexión con Supabase no está configurada.")

    try:
        rpc_params = {
            'query_text': request.query_text,
            'query_embedding': request.embedding,
            'match_count': request.limit,
            'filter': request.filter,
            'rrf_k': request.rrf_k,
            'similarity_threshold': request.similarity_threshold
        }
        result = supabase.rpc('hybrid_search_v2_with_details', rpc_params).execute()
        documents = result.data if result.data else []
        execution_time = round(asyncio.get_event_loop().time() - start_time, 3)
        return SearchResult(
            query=request.query_text,
            results_count=len(documents),
            documents=documents,
            execution_time_seconds=execution_time,
            timestamp=start_time
        )
    except Exception as e:
        logger.error(f"Error inesperado en la búsqueda por vector en Supabase: {e}", exc_info=True)
        raise HybridSearchError(f"Error en la base de datos durante la búsqueda por vector: {str(e)}")