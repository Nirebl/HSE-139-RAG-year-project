from collections.abc import Callable, Mapping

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
        *,
        bge_model_id: str | None = None,
        index_ready: Callable[[ComponentId, str], bool] | None = None,
    ) -> None:
        self.configuration = configuration
        self.bge_model_id = bge_model_id
        self._pipelines = {
            pipeline.id: pipeline for pipeline in configuration.pipelines
        }
        self._searchers = dict(searchers) if searchers is not None else {}
        self._index_ready = index_ready

    def _available(self, component: ComponentId, domain: str) -> bool:
        if (component, domain) not in self._searchers:
            return False
        if self._index_ready is None:
            return True
        try:
            return self._index_ready(component, domain)
        except SearchUnavailable:
            return False

    def is_pipeline_ready(self, pipeline: PipelineConfig) -> bool:
        """Report readiness for all domains advertised by the pipeline."""
        return all(
            self._available(component, domain)
            for domain in pipeline.domains
            for component in pipeline.components
        )

    def status(self) -> SearchStatus:
        default = self.configuration.default_pipeline
        pipeline = self._pipelines[default]
        domains = dict.fromkeys(
            domain
            for pipeline in self.configuration.pipelines
            for domain in pipeline.domains
        )
        return SearchStatus(
            domains=tuple(domains),
            default_pipeline=default,
            pipeline_ready=all(
                (component, domain) in self._searchers
                for domain in pipeline.domains
                for component in pipeline.components
            ),
            indexes_ready=self.is_pipeline_ready(pipeline),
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
            if not self._available(component, domain):
                raise SearchUnavailable(
                    f"Pipeline {pipeline.id} is unavailable for {domain}"
                )
            searchers.append(self._searchers[component, domain])
        return tuple(searchers)
