"""Factory class for instantiating components by string name."""
from typing import Any, Dict


class ComponentFactory:
    """Factory for creating components by string name."""
    
    @staticmethod
    def create_model(name: str, **kwargs) -> Any:
        """Create a model instance by name."""
        from models.registry import get_model
        return get_model(name, **kwargs)
    
    @staticmethod
    def create_dataset(name: str, **kwargs) -> Any:
        """Create a dataset instance by name."""
        from datasets.registry import get_dataset
        return get_dataset(name, **kwargs)
    
    @staticmethod
    def create_loss(name: str, **kwargs) -> Any:
        """Create a loss function by name."""
        from losses.registry import get_loss
        return get_loss(name, **kwargs)
    
    @staticmethod
    def create_scheduler(name: str, optimizer, **kwargs) -> Any:
        """Create a scheduler instance by name."""
        from schedulers.registry import get_scheduler
        return get_scheduler(name, optimizer, **kwargs)
    
    @staticmethod
    def create_callback(name: str, **kwargs) -> Any:
        """Create a callback instance by name."""
        from callbacks.registry import get_callback
        return get_callback(name, **kwargs)
    
    @staticmethod
    def create_datamodule(name: str, **kwargs) -> Any:
        """Create a datamodule instance by name."""
        from datasets.registry import get_dataset
        # DataModule is also registered as a dataset type
        return get_dataset(name, **kwargs)

