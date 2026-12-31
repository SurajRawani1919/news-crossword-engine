"""The creator's saved strategy, its history, and rollback."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import CONFIG_DIR, DATA_DIR, LOG_DIR
from app.learning.player_model import PlayerModel
from app.storage.json_repository import load_json, save_json


class Strategy(BaseModel):
    """Everything the creator is allowed to change about itself."""

    version: int = 0
    trained_rounds: int = 0
    player_model: PlayerModel = Field(default_factory=PlayerModel)
    headline_share: float = 0.5
    guidelines: list[str] = Field(default_factory=list)

    def summary(self) -> dict:
        return {"version": self.version, "headline_share": self.headline_share, "guidelines": self.guidelines,
                "player_model": self.player_model.named()}


def strategy_path() -> Path:
    return CONFIG_DIR / "creator_strategy.json"


def history_path(version: int) -> Path:
    return DATA_DIR / "training" / "strategies" / f"v{version}.json"


def load_strategy() -> Strategy:
    path = strategy_path()
    return Strategy.model_validate(load_json(path)) if path.exists() else Strategy()


def save_strategy(strategy: Strategy) -> None:
    save_json(history_path(strategy.version), strategy.model_dump())
    save_json(strategy_path(), strategy.model_dump())


def rollback(version: int) -> Strategy:
    """Make an earlier saved version current again."""
    path = history_path(version)
    if not path.exists():
        raise FileNotFoundError(f"No saved strategy v{version}")
    strategy = Strategy.model_validate(load_json(path))
    save_json(strategy_path(), strategy.model_dump())
    return strategy


def start_fresh() -> None:
    """Move the previous run to data/archive and reset the strategy. Nothing is deleted."""
    target = DATA_DIR / "archive" / datetime.now().strftime("%Y%m%d-%H%M%S")
    for name in ("training", "final", "control", "puzzles", "candidate_words", "player_results"):
        if (DATA_DIR / name).exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(DATA_DIR / name, target / name)
    if (LOG_DIR / "improvement_log.json").exists():
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(LOG_DIR / "improvement_log.json", target / "improvement_log.json")
    save_strategy(Strategy())
