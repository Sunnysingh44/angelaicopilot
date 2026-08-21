"""Configuration for the local LLM integration.

Single source of truth: LocalLLMConfig owns every default and every
validation rule; LLMSettings exists only to hydrate it from the
environment. The service imports from here — never the reverse.

Note: defaults live as module constants on purpose. With slots=True,
field defaults are shadowed by slot member descriptors on the class,
so `LocalLLMConfig.model` would *not* return the default string.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"
DEFAULT_TIMEOUT = 120.0  # read budget for blocking (non-stream) calls
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2048  # sent to Ollama as num_predict
DEFAULT_KEEP_ALIVE = "5m"  # top-level Ollama field, not an option


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a float, got {raw!r}") from None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an int, got {raw!r}") from None


@dataclass(frozen=True, slots=True)
class LocalLLMConfig:
    """Validated, immutable configuration for LocalLLMService."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    keep_alive: str = DEFAULT_KEEP_ALIVE

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must not be blank")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.connect_timeout <= 0:
            raise ValueError("connect_timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0.0, 2.0]")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Environment-facing view of LocalLLMConfig."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS

    @classmethod
    def from_env(cls) -> LLMSettings:
        """Hydrate settings from OLLAMA_* environment variables."""
        return cls(
            base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("OLLAMA_MODEL", DEFAULT_MODEL),
            timeout=_env_float("OLLAMA_TIMEOUT", DEFAULT_TIMEOUT),
            max_retries=_env_int("OLLAMA_MAX_RETRIES", DEFAULT_MAX_RETRIES),
            temperature=_env_float("OLLAMA_TEMPERATURE", DEFAULT_TEMPERATURE),
            max_tokens=_env_int("OLLAMA_MAX_TOKENS", DEFAULT_MAX_TOKENS),
        )

    def to_config(self) -> LocalLLMConfig:
        """Convert to the service-facing configuration object."""
        return LocalLLMConfig(**asdict(self))
