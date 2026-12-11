"""Dataset registry for string-based instantiation."""
from typing import Any, Dict, Type

_REGISTRY: Dict[str, Type] = {}


def register(name: str):
    """Register a dataset class with a name."""
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset(name: str, **kwargs) -> Any:
    """Get a dataset instance by name."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](**kwargs)


def get_dataset_class(name: str) -> Type:
    """Get a registered dataset/datamodule class by name."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_datasets() -> list:
    """List all registered dataset names."""
    return list(_REGISTRY.keys())

