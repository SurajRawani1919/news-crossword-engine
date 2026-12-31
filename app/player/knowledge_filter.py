"""What each persona has read: full text for its topics, headlines for the rest."""
from __future__ import annotations

from app.models import Article
from app.player.personas import Persona


def build_knowledge(articles: list[Article], persona: Persona) -> str:
    """Render the persona's morning reading. No marker shows which stories the puzzle uses."""
    full = [a for a in articles if a.category in persona.full_access]
    rest = [a for a in articles if a.category not in persona.full_access]
    parts = ["STORIES YOU READ IN FULL"]
    parts += [f"## {a.title}\n{a.content}" for a in full]
    parts += ["HEADLINES YOU ONLY GLANCED AT"]
    parts += [f"- {a.title}" for a in rest]
    return "\n\n".join(parts)
