from collections.abc import Mapping

from incident_copilot.application.interfaces import PageSearcher, SearchStatus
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

    def is_pipeline_ready(self, pipeline: PipelineConfig) -> bool:
        """Report readiness for all domains advertised by the pipeline."""
        return all(
            (component, domain) in self._searchers
            for domain in pipeline.domains
            for component in pipeline.components
        )

    def status(self) -> SearchStatus:
        default = self.configuration.default_pipeline
        ready = self.is_pipeline_ready(self._pipelines[default])
        domains = dict.fromkeys(
            domain
            for pipeline in self.configuration.pipelines
            for domain in pipeline.domains
        )
        return SearchStatus(
            domains=tuple(domains),
            default_pipeline=default,
            pipeline_ready=ready,
            indexes_ready=ready,
        )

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
