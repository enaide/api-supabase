# app/core/config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # Configuración de la aplicación
    APP_VERSION: str = "2.3.0" # Versión incrementada para reflejar los nuevos endpoints
    PROJECT_NAME: str = "Hybrid Search API"
    
    # Configuración del servidor
    PORT: int = int(os.getenv('PORT', '8001'))
    HOST: str = os.getenv('HOST', '0.0.0.0')
    RELOAD: bool = os.getenv('RELOAD', 'false').lower() == 'true'
    
    # Configuración de CORS
    CORS_ORIGINS: list[str] = os.getenv('CORS_ORIGINS', '*').split(',')
    
    # Configuración de servicios externos
    SUPABASE_URL: str = os.getenv('SUPABASE_URL')
    SUPABASE_KEY: str = os.getenv('SUPABASE_KEY')
    OLLAMA_BASE_URL: str = os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434') # Usar IP es más robusto
    
    # Configuración de peticiones
    REQUEST_TIMEOUT: float = float(os.getenv('REQUEST_TIMEOUT', '30.0'))
    MAX_RETRIES: int = int(os.getenv('MAX_RETRIES', '3'))
    EXPECTED_EMBEDDING_DIMENSIONS: int = 768

# Crear una única instancia de la configuración para ser usada en toda la app
settings = Settings()