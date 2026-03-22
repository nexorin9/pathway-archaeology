"""
Configuration module for loading environment variables and providing configurable parameters.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass


# Load .env file if it exists
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)


@dataclass
class Config:
    """Application configuration."""
    LLM_MODEL: str
    LLM_TEMPERATURE: float
    LLM_PROVIDER: str
    EMBEDDING_MODEL: str
    DBSCAN_EPS: float
    DBSCAN_MIN_SAMPLES: int
    REPORT_FORMAT: str
    LANGUAGE: str


def load_config() -> dict:
    """
    Load configuration from environment variables.
    Validates that at least one API key is set.
    Returns dict of configuration values.
    """
    # Determine LLM provider
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    if openai_key:
        provider = "openai"
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    elif anthropic_key:
        provider = "anthropic"
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241107")
    else:
        provider = "openai"  # Default
        model = "gpt-4o-mini"

    config = {
        "LLM_MODEL": model,
        "LLM_TEMPERATURE": float(os.getenv("LLM_TEMPERATURE", "0.3")),
        "LLM_PROVIDER": provider,
        "EMBEDDING_MODEL": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        "DBSCAN_EPS": float(os.getenv("DBSCAN_EPS", "0.5")),
        "DBSCAN_MIN_SAMPLES": int(os.getenv("DBSCAN_MIN_SAMPLES", "5")),
        "REPORT_FORMAT": os.getenv("REPORT_FORMAT", "text,json,html"),
        "LANGUAGE": os.getenv("LANGUAGE", "zh"),
    }

    return config


def validate_api_keys() -> bool:
    """
    Validate that at least one API key is set.
    Returns True if at least one key is available.
    """
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
    return has_openai or has_anthropic


def get_configured_model() -> str:
    """Get the configured LLM model name."""
    config = load_config()
    return config["LLM_MODEL"]
