from typing import Protocol

from langchain_openai import ChatOpenAI

from src.config import get_llm


class LLMClient(Protocol):
    """Interface for retrieving an LLM client instance."""

    def get_llm(self, temperature: float = 0) -> ChatOpenAI:
        """Return a configured LLM client."""


class OpenAIClient:
    """OpenAI-backed LLM client."""

    def get_llm(self, temperature: float = 0) -> ChatOpenAI:
        """Return a ChatOpenAI client with the configured model/key."""
        return get_llm(temperature=temperature)
