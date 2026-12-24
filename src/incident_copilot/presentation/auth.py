from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Response
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict, Field

from incident_copilot.application.auth import USERNAME_PATTERN, AuthService
from incident_copilot.domain.users import Role
from incident_copilot.presentation.dependencies import get_auth_service
from incident_copilot.presentation.errors import (
    INVALID_REQUEST,
    STORAGE_UNAVAILABLE,
    UNAUTHORIZED,
    error_response,
)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(
        pattern=f"^{USERNAME_PATTERN}$",
        description="3 to 64 characters. Start with a letter or digit.",
        examples=["demo-user"],
    )
    password: str = Field(
        min_length=12, max_length=128, description="12 to 128 characters."
    )


class UserResponse(BaseModel):
    id: UUID
    username: str
    role: Role


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@router.post(
    "/register",
    summary="Register a user",
    description=(
        "Public. Send a JSON username and password. The response includes the user ID, "
        "lowercase username and USER role. A duplicate username returns 409. "
        "Invalid fields return 422."
    ),
    response_model=UserResponse,
    status_code=201,
    responses={
        409: error_response("duplicate_username"),
        422: INVALID_REQUEST,
        503: STORAGE_UNAVAILABLE,
    },
)
def register(
    body: RegisterRequest,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> UserResponse:
    user = auth.register(body.username, body.password)

    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role,
    )


@router.post(
    "/token",
    summary="Get a bearer token",
    description=(
        "Public. Submit username and password as an OAuth2 password form "
        "(application/x-www-form-urlencoded). The response contains an access token "
        "and its type. Invalid credentials return 401. Missing fields return 422. "
        "In Swagger UI, use Authorize to send the token with protected requests."
    ),
    response_model=TokenResponse,
    responses={401: UNAUTHORIZED, 422: INVALID_REQUEST, 503: STORAGE_UNAVAILABLE},
)
def token(
    response: Response,
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> TokenResponse:
    access_token = auth.login(form.username, form.password)

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return TokenResponse(access_token=access_token)
