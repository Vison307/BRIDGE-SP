"""Model registry for string-based instantiation."""
from typing import Any, Dict, Type

_REGISTRY: Dict[str, Type] = {}


def register(name: str):
    """Register a model class with a name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs) -> Any:
    """Get a model instance by name."""
    import models  # noqa: F401

    if name not in _REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](**kwargs)


def get_model_class(name: str) -> Type:
    """Get a registered model class by name."""
    import models  # noqa: F401

    if name not in _REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_models() -> list:
    """List all registered model names."""
    return list(_REGISTRY.keys())

