from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from incident_copilot.application.interfaces import UserRepository
from incident_copilot.config import Settings
from incident_copilot.presentation.dependencies import get_resources, get_users
from incident_copilot.presentation.search import PipelineResponse, pipeline_catalogue
from incident_copilot.runtime import Resources

router = APIRouter(tags=["System"])


class ModelInfo(BaseModel):
    id: str
    role: str


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
    domains: tuple[str, ...]
    default_pipeline: str | None
    prediction: str
    model: ModelInfo | None
    pipelines: tuple[PipelineResponse, ...]


class LiveResponse(BaseModel):
    status: Literal["alive"]


class HealthChecks(BaseModel):
    database: bool
    default_pipeline: bool
    indexes: bool


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: HealthChecks


@router.get(
    "/live",
    summary="Check HTTP liveness",
    description=(
        "Public. No input. Returns alive while the HTTP application is running, "
        "including during a database or index outage."
    ),
)
def live() -> LiveResponse:
    return LiveResponse(status="alive")


@router.get(
    "/info",
    summary="Describe the search service",
    description=(
        "Public. No input. Returns the service version, search task, model and its role, "
        "domains, default pipeline and readiness of each configured method."
    ),
    response_model=InfoResponse,
)
def info(
    request: Request,
    resources: Annotated[Resources, Depends(get_resources)],
) -> InfoResponse:
    settings = cast(Settings, request.app.state.settings)
    search = resources.search_status()
    registry = resources.search_registry
    model = None
    if registry is not None and registry.bge_model_id is not None:
        model = ModelInfo(
            id=registry.bge_model_id,
            role="Encodes queries and documentation passages for semantic search.",
        )

    return InfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        description="Technical documentation retrieval service",
        domains=search.domains,
        default_pipeline=search.default_pipeline,
        prediction="A ranked list of documentation pages matching the query.",
        model=model,
        pipelines=pipeline_catalogue(resources).pipelines,
    )


@router.get(
    "/health",
    summary="Check readiness for the default search",
    description=(
        "Public. No input. Returns the database, default pipeline and index checks. "
        "HTTP 200 means all checks passed. HTTP 503 includes the failed checks."
    ),
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "Service not ready"}},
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
