from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

type ComponentId = Literal["bm25", "bge"]
type NonEmptyString = Annotated[str, StringConstraints(min_length=1)]
type PositiveLimit = Annotated[int, Field(gt=0)]


class RrfConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    k_rrf: PositiveLimit
    candidate_depth: PositiveLimit


class PipelineConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, str_strip_whitespace=True
    )

    id: NonEmptyString
    version: NonEmptyString
    description: NonEmptyString
    domains: Annotated[tuple[NonEmptyString, ...], Field(min_length=1)]
    components: Annotated[tuple[ComponentId, ...], Field(min_length=1)]
    rrf: RrfConfig | None = None

    @model_validator(mode="after")
    def validate_dependencies(self) -> Self:
        if len(set(self.domains)) != len(self.domains):
            raise ValueError(f"Pipeline {self.id!r} has duplicate domains")
        if len(set(self.components)) != len(self.components):
            raise ValueError(f"Pipeline {self.id!r} has duplicate components")
        if (len(self.components) > 1) != (self.rrf is not None):
            raise ValueError("RRF is required exactly when combining components")
        return self


class SearchConfiguration(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, str_strip_whitespace=True
    )

    default_pipeline: NonEmptyString
    default_top_k: PositiveLimit
    max_top_k: PositiveLimit
    pipelines: Annotated[tuple[PipelineConfig, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_pipelines(self) -> Self:
        pipeline_ids = {pipeline.id for pipeline in self.pipelines}
        if len(pipeline_ids) != len(self.pipelines):
            raise ValueError("Duplicate pipeline ID")
        if self.default_pipeline not in pipeline_ids:
            raise ValueError("Unknown default pipeline")
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k must not exceed max_top_k")
        for pipeline in self.pipelines:
            if (
                pipeline.rrf is not None
                and pipeline.rrf.candidate_depth < self.max_top_k
            ):
                raise ValueError("RRF candidate_depth must cover max_top_k")
        return self
