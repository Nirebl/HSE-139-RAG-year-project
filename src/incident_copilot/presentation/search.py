from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from incident_copilot.application.search import SearchService
from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.domain.search import SearchRequest, SearchResult
from incident_copilot.domain.users import User
from incident_copilot.presentation.dependencies import get_current_user, get_resources
from incident_copilot.runtime import Resources

router = APIRouter(tags=["Search"])


class PipelineResponse(BaseModel):
    id: str
    version: str
    description: str
    domains: tuple[str, ...]
    ready: bool


class ModelsResponse(BaseModel):
    default_pipeline: str | None
    pipelines: tuple[PipelineResponse, ...]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    domain: str = Field(min_length=1)
    pipeline_id: str | None = Field(default=None, min_length=1)
    top_k: Annotated[int, Field(ge=1)] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Result limit. Omit to use the configured default.",
    )

    @field_validator("top_k")
    @classmethod
    def reject_null_top_k(cls, value: int | None) -> int:
        if value is None:
            raise ValueError("top_k must be an integer when provided")
        return value


@router.get("/models")
def models(resources: Annotated[Resources, Depends(get_resources)]) -> ModelsResponse:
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


@router.post(
    "/forward",
    responses={
        401: {"description": "Missing or invalid bearer token"},
        503: {"description": "Search pipeline or required storage unavailable"},
    },
)
def forward(
    body: ForwardRequest,
    user: Annotated[User, Depends(get_current_user)],
    resources: Annotated[Resources, Depends(get_resources)],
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
        resources.search_recorder(),
    )
