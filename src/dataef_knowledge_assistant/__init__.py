"""Application entrypoint package for dataef-knowledge-assistant."""

from dataef_knowledge_assistant.cli import app


def main() -> None:
    """Invoke the Typer CLI application."""
    app()


__all__ = ["app", "main"]
