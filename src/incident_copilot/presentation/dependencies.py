from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer

from incident_copilot.application.auth import AuthService
from incident_copilot.domain.exceptions import PermissionDenied
from incident_copilot.domain.users import Role, User
from incident_copilot.runtime import Resources

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def get_auth_service(request: Request) -> AuthService:
    return cast(AuthService, request.app.state.auth)


def get_resources(request: Request) -> Resources:
    return cast(Resources, request.app.state.resources)


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> User:
    return auth.current_user(token)


def require_admin(
    user: Annotated[User, Depends(get_current_user)],
) -> User:
    if user.role != Role.ADMIN:
        raise PermissionDenied("Administrator permissions required")

    return user
