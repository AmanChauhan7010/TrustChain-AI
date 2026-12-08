"""Domain-specific exceptions for fail-safe runtime behavior."""


class ModelArtifactIntegrityError(RuntimeError):
    """Raised when a required ML model artifact is missing, corrupted, or schema-incompatible."""
