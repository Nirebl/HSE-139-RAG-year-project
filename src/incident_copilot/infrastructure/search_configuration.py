from functools import cache
from importlib.resources import files

from pydantic import ValidationError

from incident_copilot.application.search_configuration import SearchConfiguration


class SearchConfigurationError(RuntimeError):
    pass


@cache
def load_search_configuration() -> SearchConfiguration:
    """Load and validate the bundled pipeline configuration once per process."""
    resource = files("incident_copilot").joinpath("search_pipelines.json")
    try:
        return SearchConfiguration.model_validate_json(resource.read_bytes())
    except (OSError, ValidationError) as exc:
        raise SearchConfigurationError("Could not load search_pipelines.json") from exc
