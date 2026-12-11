"""Loss function registry for string-based instantiation."""
from typing import Dict, Callable, Any

_REGISTRY: Dict[str, Callable] = {}


def register(name: str):
    """Register a loss function with a name."""
    def decorator(func_or_class):
        _REGISTRY[name] = func_or_class
        return func_or_class
    return decorator


def get_loss(name: str, **kwargs) -> Any:
    """Get a loss function by name."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown loss: {name}. Available: {list(_REGISTRY.keys())}")
    loss_fn = _REGISTRY[name]
    # If it's a class, instantiate it; if it's a function, return it
    if isinstance(loss_fn, type):
        return loss_fn(**kwargs)
    return loss_fn


def list_losses() -> list:
    """List all registered loss names."""
    return list(_REGISTRY.keys())

