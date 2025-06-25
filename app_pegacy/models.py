# models.py
from typing import Annotated, List, Dict, Any, Optional
from pydantic import BaseModel, Field, ConfigDict

# --- Modelos de Solicitud y Respuesta ---

class SearchRequest(BaseModel):
    """
    Representa una solicitud de búsqueda con validación declarativa.
    """
    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
        extra='forbid'
    )
    
    query: Annotated[str, Field(
        min_length=1, 
        max_length=1000, 
        description="Consulta de búsqueda"
    )]
    
    limit: Annotated[int, Field(
        default=10, 
        ge=1, # ge = greater than or equal to
        le=100, # le = less than or equal to
        description="Número máximo de resultados"
    )]

class SearchResult(BaseModel):
    """
    Representa el resultado de una búsqueda exitosa.
    Los errores se manejan a través de excepciones, no de campos en este modelo.
    """
    query: str
    results_count: int
    documents: List[Dict[str, Any]]
    execution_time_seconds: float
    timestamp: float

class HealthCheck(BaseModel):
    """
    Modelo para la respuesta del endpoint de verificación de salud.
    """
    healthy: bool
    checks: Dict[str, bool]
    timestamp: float
    version: str = "2.1.0"
    uptime_seconds: Optional[float] = None

class ErrorResponse(BaseModel):
    """
    Modelo estandarizado para respuestas de error.
    """
    error: str
    status_code: int
    timestamp: str
    request_id: Optional[str] = None

# --- Excepciones Personalizadas ---

class EmbeddingError(Exception):
    """Error específico para la generación de embeddings."""
    pass

class HybridSearchError(Exception):
    """Error específico para la búsqueda híbrida en la base de datos."""
    pass

class ConfigurationError(Exception):
    """Error relacionado con la configuración del sistema (ej. variables de entorno faltantes)."""
    pass