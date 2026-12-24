from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from incident_copilot.domain.exceptions import (
    DomainError,
    DuplicateUsername,
    InvalidCredentials,
    InvalidInput,
    PermissionDenied,
    SearchUnavailable,
    StorageUnavailable,
)

ERRORS: dict[type[Exception], tuple[int, str]] = {
    InvalidInput: (422, "invalid_input"),
    DuplicateUsername: (409, "duplicate_username"),
    InvalidCredentials: (401, "invalid_credentials"),
    PermissionDenied: (403, "permission_denied"),
    SearchUnavailable: (503, "search_unavailable"),
    StorageUnavailable: (503, "storage_unavailable"),
}


class ErrorResponse(BaseModel):
    detail: str


def error_response(description: str) -> dict[str, Any]:
    return {"model": ErrorResponse, "description": description}


INVALID_REQUEST = error_response("invalid_request")
STORAGE_UNAVAILABLE = error_response("storage_unavailable")
UNAUTHORIZED = {
    **error_response("Missing or invalid bearer token, or invalid credentials"),
    "headers": {
        "WWW-Authenticate": {"schema": {"type": "string", "example": "Bearer"}}
    },
}


async def handle_domain_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    status, code = ERRORS.get(type(exc), (500, "internal_error"))

    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None

    return JSONResponse(
        status_code=status,
        content=ErrorResponse(detail=code).model_dump(),
        headers=headers,
    )


async def handle_validation_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(detail="invalid_request").model_dump(),
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, handle_domain_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
