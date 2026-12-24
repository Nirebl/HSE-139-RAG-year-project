from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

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


async def handle_domain_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    status, code = ERRORS.get(type(exc), (500, "internal_error"))

    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None

    return JSONResponse(
        status_code=status,
        content={"detail": code},
        headers=headers,
    )


async def handle_validation_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "invalid_request"},
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, handle_domain_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
