"""Scheduler registry for string-based instantiation."""
from typing import Dict, Type, Any

_REGISTRY: Dict[str, Type] = {}


def register(name: str):
    """Register a scheduler class with a name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_scheduler(name: str, optimizer, **kwargs) -> Any:
    """Get a scheduler instance by name."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown scheduler: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](optimizer=optimizer, **kwargs)


def list_schedulers() -> list:
    """List all registered scheduler names."""
    return list(_REGISTRY.keys())

