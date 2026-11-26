# wiig-nli/api/models.py
from pydantic import BaseModel, Field


class NliRequest(BaseModel):
    request_id:          str | None = None
    text:                str
    hypotheses:          list[str]
    threshold:           float | None = None
    blacklist:           bool = False
    hypothesis_template: str = "{}"


class ScorePair(BaseModel):
    hypothesis: str
    score:      float = Field(ge=0.0, le=1.0)


class NliResponse(BaseModel):
    request_id: str | None = None
    scores:     list[ScorePair]      # input order; len < len(hypotheses) => short-circuited


class ClassifyRequest(BaseModel):
    """The zero-shot pipeline as is. multi_label=False is the softmax
    pick-the-best-of-N (wiig-geotag uses it to type places and break ties);
    multi_label=True scores each label on its own."""
    request_id:          str | None = None
    text:                str
    labels:              list[str]
    multi_label:         bool = True
    hypothesis_template: str = "{}"


class ClassifyResponse(BaseModel):
    request_id: str | None = None
    labels:     list[str]            # sorted by score, best first
    scores:     list[float]
