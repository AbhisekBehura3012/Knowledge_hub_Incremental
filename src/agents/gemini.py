"""Gemini LLM helper."""

from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import settings


def get_gemini_llm(temperature=0.0, callbacks=None):
    settings.validate_api_key()
    return ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=temperature,
        callbacks=callbacks,
    )
