"""Custom exception hierarchy for nemotron-vietnam-ml.

All exceptions inherit from :class:`NemotronError` so callers can
catch any agent-specific failure with a single ``except`` clause
while still distinguishing sub-categories when needed.
"""

from __future__ import annotations


class NemotronError(Exception):
    """Base class for all nemotron-vietnam-ml errors."""


class ConfigurationError(NemotronError):
    """Raised when configuration is missing, malformed, or invalid."""


class DatasetError(NemotronError):
    """Raised when the persona dataset cannot be loaded or parsed."""


class ModelUnavailableError(NemotronError):
    """Raised when a required HuggingFace model cannot be loaded."""


class LLMProviderError(NemotronError):
    """Raised when every LLM provider in the chain fails."""


class QualityGateError(NemotronError):
    """Raised when a sub-project result fails a configured quality gate."""


class StyleNotSupportedError(NemotronError):
    """Raised when an unknown style label is requested."""


class PersonaNotFoundError(NemotronError):
    """Raised when a requested persona id does not exist."""


class CostGateExceededError(NemotronError):
    """Raised when a single experiment would exceed the configured cost cap."""
