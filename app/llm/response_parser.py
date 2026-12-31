"""Turn model text into validated objects."""
from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


class LLMResponseError(ValueError):
    """The model's reply was not the JSON we asked for."""


def parse_json(text: str, schema: type[M]) -> M:
    """Validate the outermost JSON object in text against schema."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise LLMResponseError(f"no JSON object in reply: {text[:200]!r}")
    try:
        return schema.model_validate(json.loads(text[start : end + 1], strict=False))
    except (json.JSONDecodeError, ValidationError) as error:
        raise LLMResponseError(f"bad JSON reply: {str(error)[:300]}") from error
