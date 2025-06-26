# app/models/schemas.py
from typing import Annotated, List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict

# --- Modelo Principal de Búsqueda Híbrida (con parámetros avanzados) ---
class SearchRequest(BaseModel):
    """
    Representa una solicitud de búsqueda híbrida con validación declarativa.
    Ahora incluye parámetros avanzados opcionales.
    """
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    
    query: Annotated[str, Field(min_length=1, max_length=1000, description="Consulta de búsqueda de texto.")]
    limit: Annotated[int, Field(default=10, ge=1, le=100, description="Número máximo de resultados a devolver.")]
    filter: Optional[Dict[str, Any]] = Field(default={}, description="Filtro JSONB para acotar la búsqueda a documentos con metadatos específicos.")
    rrf_k: Optional[int] = Field(default=50, gt=0, description="Parámetro de ranking para Reciprocal Rank Fusion (RRF).")
    similarity_threshold: Optional[float] = Field(default=0.0, ge=0.0, le=1.0, description="Umbral mínimo de similitud semántica (0.0 a 1.0).")

# --- Modelo de Respuesta de Búsqueda ---
class SearchResult(BaseModel):
    query: str
    results_count: int
    documents: List[Dict[str, Any]]
    execution_time_seconds: float
    timestamp: float

# --- NUEVOS MODELOS PARA EL FLUJO DE DOS PASOS ---

class EmbeddingRequest(BaseModel):
    """Solicitud para generar un embedding a partir de un texto."""
    text: Annotated[str, Field(min_length=1, max_length=4000, description="Texto a convertir en un vector de embedding.")]
    model: Optional[str] = Field(default="nomic-embed-text", description="El modelo de embedding a utilizar (opcional).")

class EmbeddingResponse(BaseModel):
    """Respuesta que contiene el vector de embedding generado."""
    text: str
    model: str
    embedding: List[float]
    dimensions: int

class SearchByVectorRequest(BaseModel):
    """Solicitud de búsqueda que utiliza un embedding pre-calculado."""
    embedding: Annotated[List[float], Field(description="El vector de embedding pre-calculado.")]
    query_text: Annotated[str, Field(min_length=1, max_length=1000, description="Texto original asociado al embedding, para la parte de búsqueda por palabra clave.")]
    limit: Annotated[int, Field(default=10, ge=1, le=100)]
    filter: Optional[Dict[str, Any]] = Field(default={})
    rrf_k: Optional[int] = Field(default=50, gt=0)
    similarity_threshold: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)

# --- Otros Modelos ---

class HealthCheck(BaseModel):
    healthy: bool
    checks: Dict[str, bool]
    timestamp: float
    version: str
    uptime_seconds: Optional[float] = None

class ErrorResponse(BaseModel):
    error: str
    status_code: int
    timestamp: str
    request_id: Optional[str] = None