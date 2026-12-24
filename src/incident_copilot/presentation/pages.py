from pydantic import BaseModel, ConfigDict


class PageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_id: str
    score: float
    rank: int
    title: str | None
    url: str | None
    snippet: str | None
