from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from incident_copilot.application.interfaces import UserRepository
from incident_copilot.config import Settings
from incident_copilot.presentation.dependencies import get_resources, get_users
from incident_copilot.runtime import Resources

router = APIRouter(tags=["System"])


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
    domains: tuple[str, ...]
    default_pipeline: str | None


class LiveResponse(BaseModel):
    status: Literal["alive"]


class HealthChecks(BaseModel):
    database: bool
    default_pipeline: bool
    indexes: bool


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: HealthChecks


@router.get("/live")
def live() -> LiveResponse:
    return LiveResponse(status="alive")


@router.get("/info", response_model=InfoResponse)
def info(
    request: Request,
    resources: Annotated[Resources, Depends(get_resources)],
) -> InfoResponse:
    settings = cast(Settings, request.app.state.settings)
    search = resources.search_status()

    return InfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        description="Technical documentation retrieval service",
        domains=search.domains,
        default_pipeline=search.default_pipeline,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health(
    response: Response,
    resources: Annotated[Resources, Depends(get_resources)],
    users: Annotated[UserRepository, Depends(get_users)],
) -> HealthResponse:
    search = resources.search_status()

    checks = HealthChecks(
        database=users.ready(),
        default_pipeline=search.pipeline_ready,
        indexes=search.indexes_ready,
    )
    ready = checks.database and checks.default_pipeline and checks.indexes

    if not ready:
        response.status_code = 503

    return HealthResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
    )
