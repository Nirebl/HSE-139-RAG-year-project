from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI

from incident_copilot.application.auth import AuthService
from incident_copilot.config import Settings
from incident_copilot.infrastructure.retrieval.factory import load_search
from incident_copilot.infrastructure.security import (
    Argon2PasswordHasher,
    JWTTokenService,
)
from incident_copilot.presentation.auth import router as auth_router
from incident_copilot.presentation.errors import register_error_handlers
from incident_copilot.presentation.history import router as history_router
from incident_copilot.presentation.search import router as search_router
from incident_copilot.presentation.stats import router as stats_router
from incident_copilot.presentation.system import router as system_router
from incident_copilot.runtime import (
    ResourceFactory,
    database_resources,
    development_resources,
)


def create_app(
    settings: Settings | None = None,
    resource_factory: ResourceFactory | None = None,
) -> FastAPI:
    config = settings if settings is not None else Settings()

    if resource_factory is not None:
        factory = resource_factory
    elif config.allow_development_storage:
        factory = development_resources
    elif config.search_enabled:
        factory = partial(database_resources, search_factory=load_search)
    else:
        factory = database_resources

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with factory(config) as resources:
            app.state.resources = resources
            app.state.settings = config

            app.state.auth = AuthService(
                resources.users,
                Argon2PasswordHasher(),
                JWTTokenService(config),
            )

            yield

    app = FastAPI(
        title=config.app_name,
        version=config.app_version,
        lifespan=lifespan,
    )

    register_error_handlers(app)

    app.include_router(auth_router)
    app.include_router(system_router)
    app.include_router(search_router)
    app.include_router(history_router)
    app.include_router(stats_router)

    return app
