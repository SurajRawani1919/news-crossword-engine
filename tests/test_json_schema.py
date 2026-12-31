import pytest
from pydantic import BaseModel

from app.llm.response_parser import LLMResponseError, parse_json
from app.storage.json_repository import load_json, save_json


class Reply(BaseModel):
    n: int


def test_parses_json_inside_other_text():
    assert parse_json('Sure:\n```json\n{"n": 3}\n```', Reply).n == 3
    assert parse_json('{"n": 1}\n{"n": 2}', Reply).n == 1


@pytest.mark.parametrize("text", ["", "no json", '{"n": "x"}', '{"n": 1', "{}"])
def test_bad_replies_raise(text):
    with pytest.raises(LLMResponseError):
        parse_json(text, Reply)


def test_json_round_trip_leaves_no_temp_file(tmp_path):
    path = tmp_path / "a" / "b.json"
    save_json(path, {"title": "Café"})
    assert load_json(path) == {"title": "Café"}
    assert [p.name for p in path.parent.iterdir()] == ["b.json"]
