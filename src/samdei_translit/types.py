"""Public response and registration types (Python 3.10+)."""
from collections.abc import Callable, Iterable, Mapping
from typing import Literal, TypedDict, TypeAlias

Mode: TypeAlias = Literal["auto", "text", "name", "place"]
DictionaryInput: TypeAlias = Mapping[str, str | list[str] | tuple[str, ...]]
Registry: TypeAlias = Callable[[], Iterable[tuple[str, str, str]]]


class Reason(TypedDict):
    source: str
    source_rank: int
    covered_tokens: int
    details: list[str]


class _OptionalExplanation(TypedDict, total=False):
    reasons: list[Reason]


class Candidate(_OptionalExplanation):
    rank: int
    text: str
    score: float
    sources: list[str]


class _OptionalStatus(TypedDict, total=False):
    detail: str
    partial_used: bool


class ModelStatus(_OptionalStatus):
    backend: str
    version: str
    configured: bool
    available: bool
    used: bool
    piece_count: int
    status: str


class Result(TypedDict):
    input: str
    mode: Mode
    model_status: ModelStatus
    candidates: list[Candidate]
    has_more: bool
