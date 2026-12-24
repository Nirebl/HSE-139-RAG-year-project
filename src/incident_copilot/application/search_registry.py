from collections.abc import Mapping

from incident_copilot.application.interfaces import PageSearcher
from incident_copilot.application.search_configuration import (
    ComponentId,
    PipelineConfig,
    SearchConfiguration,
)
from incident_copilot.domain.exceptions import InvalidInput, SearchUnavailable
from incident_copilot.domain.search import SearchRequest


class SearchRegistry:
    def __init__(
        self,
        configuration: SearchConfiguration,
        searchers: Mapping[tuple[ComponentId, str], PageSearcher] | None = None,
    ) -> None:
        self.configuration = configuration
        self._pipelines = {
            pipeline.id: pipeline for pipeline in configuration.pipelines
        }
        self._searchers = dict(searchers) if searchers is not None else {}

    def resolve(self, request: SearchRequest) -> PipelineConfig:
        pipeline_id = request.pipeline_id
        if pipeline_id is None:
            pipeline_id = self.configuration.default_pipeline
        pipeline = self._pipelines.get(pipeline_id)
        if pipeline is None:
            raise InvalidInput(f"Unknown search pipeline: {pipeline_id}")
        if request.domain not in pipeline.domains:
            raise InvalidInput(
                f"Unsupported domain for pipeline {pipeline_id}: {request.domain}"
            )
        return pipeline

    def searchers_for(
        self, pipeline: PipelineConfig, domain: str
    ) -> tuple[PageSearcher, ...]:
        """Return the initialized dependencies of a resolved pipeline for its domain."""
        searchers: list[PageSearcher] = []
        for component in pipeline.components:
            searcher = self._searchers.get((component, domain))
            if searcher is None:
                raise SearchUnavailable(
                    f"Pipeline {pipeline.id} is unavailable for {domain}"
                )
            searchers.append(searcher)
        return tuple(searchers)
