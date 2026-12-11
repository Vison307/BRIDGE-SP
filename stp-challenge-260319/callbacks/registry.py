"""Callback registry for string-based instantiation."""
from typing import Dict, Type, Any

_REGISTRY: Dict[str, Type] = {}


def register(name: str):
    """Register a callback class with a name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_callback(name: str, **kwargs) -> Any:
    """Get a callback instance by name."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown callback: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](**kwargs)


def list_callbacks() -> list:
    """List all registered callback names."""
    return list(_REGISTRY.keys())

