# app/exceptions/handlers.py
import logging
import os
from datetime import datetime
from fastapi import Request, status
from fastapi.responses import JSONResponse

from app.models.schemas import ErrorResponse

logger = logging.getLogger(__name__)

def generate_request_id() -> str:
    return f"req_{os.urandom(4).hex()}"

async def general_exception_handler(request: Request, exc: Exception):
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