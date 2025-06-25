# app/exceptions/custom_exceptions.py

class EmbeddingError(Exception):
    """Error específico para la generación de embeddings."""
    pass

class HybridSearchError(Exception):
    """Error específico para la búsqueda híbrida en la base de datos."""
    pass

class ConfigurationError(Exception):
    """Error relacionado con la configuración del sistema."""
    pass