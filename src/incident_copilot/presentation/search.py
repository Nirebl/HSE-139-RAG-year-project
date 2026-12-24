from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from incident_copilot.application.interfaces import SearchRecorder
from incident_copilot.application.search import SearchService
from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.domain.search import SearchRequest, SearchResult
from incident_copilot.domain.users import User
from incident_copilot.presentation.dependencies import (
    get_current_user,
    get_resources,
    get_search_recorder,
)
from incident_copilot.presentation.errors import UNAUTHORIZED, error_response
from incident_copilot.presentation.pages import PageResponse
from incident_copilot.runtime import Resources

router = APIRouter(tags=["Search"])


class PipelineResponse(BaseModel):
    id: str
    version: str
    description: str
    domains: tuple[str, ...]
    ready: bool = Field(
        description="All required indexes are ready in every listed domain."
    )


class ModelsResponse(BaseModel):
    default_pipeline: str | None
    pipelines: tuple[PipelineResponse, ...]


class ForwardResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    query: str
    domain: str
    top_k: int
    pipeline_id: str
    pipeline_version: str
    snapshot_id: str
    results: list[PageResponse]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    query: str = Field(
        min_length=1,
        max_length=2000,
        pattern=r"^[^\x00]+$",
        examples=["How to normalize a colormap?"],
    )
    domain: str = Field(min_length=1, examples=["matplotlib"])
    pipeline_id: str | None = Field(
        default=None,
        min_length=1,
        description="Choose bm25, bge or hybrid. Omit to use the default from GET /models.",
        examples=["hybrid"],
    )
    top_k: Annotated[int, Field(ge=1)] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Result limit. The bundled configuration permits 1–20 and defaults to 5.",
    )

    @field_validator("top_k")
    @classmethod
    def reject_null_top_k(cls, value: int | None) -> int:
        if value is None:
            raise ValueError("top_k must be an integer when provided")
        return value


def pipeline_catalogue(resources: Resources) -> ModelsResponse:
    registry = resources.search_registry
    if registry is None:
        return ModelsResponse(default_pipeline=None, pipelines=())
    return ModelsResponse(
        default_pipeline=registry.configuration.default_pipeline,
        pipelines=tuple(
            PipelineResponse(
                id=pipeline.id,
                version=pipeline.version,
                description=pipeline.description,
                domains=pipeline.domains,
                ready=registry.is_pipeline_ready(pipeline),
            )
            for pipeline in registry.configuration.pipelines
        ),
    )


@router.get(
    "/models",
    summary="List configured search pipelines",
    description=(
        "Public. No input. Returns the default pipeline and each method's ID, version, "
        "description, supported domains and readiness. A pipeline is ready when all "
        "required indexes are available in every listed domain."
    ),
)
def models(resources: Annotated[Resources, Depends(get_resources)]) -> ModelsResponse:
    return pipeline_catalogue(resources)


@router.post(
    "/forward",
    response_model=ForwardResponse,
    summary="Search documentation and save the ranked pages to your history",
    description=(
        "Bearer token required. Send a JSON query and domain. Optionally select a pipeline "
        "from GET /models and a result limit. The response includes the resolved pipeline, "
        "corpus snapshot and ranked pages. An empty list is a successful search. "
        "The service saves the result to your history. Invalid input returns 422. "
        "Unavailable search or storage returns 503."
    ),
    responses={
        401: UNAUTHORIZED,
        422: error_response(
            "Invalid request, unknown domain or pipeline, or excessive result limit"
        ),
        503: error_response("search_unavailable or storage_unavailable"),
        500: {
            "description": "Unexpected search failure",
            "content": {"text/plain": {"schema": {"type": "string"}}},
        },
    },
)
def forward(
    body: ForwardRequest,
    user: Annotated[User, Depends(get_current_user)],
    resources: Annotated[Resources, Depends(get_resources)],
    recorder: Annotated[SearchRecorder | None, Depends(get_search_recorder)],
) -> SearchResult:
    registry = resources.search_registry
    if registry is None:
        raise SearchUnavailable("No search pipelines are configured")
    top_k = (
        body.top_k if body.top_k is not None else registry.configuration.default_top_k
    )
    return SearchService(registry).forward(
        SearchRequest(
            query=body.query,
            domain=body.domain,
            top_k=top_k,
            pipeline_id=body.pipeline_id,
        ),
        user.id,
        recorder,
    )
