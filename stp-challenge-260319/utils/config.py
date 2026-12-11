"""Configuration management supporting YAML and command-line arguments."""
import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager supporting YAML files and command-line overrides."""
    
    def __init__(self, config_path: Optional[str] = None, config_dict: Optional[Dict[str, Any]] = None, **kwargs):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML configuration file
            config_dict: Optional dictionary to initialize config from
            **kwargs: Additional configuration values
        """
        self.config: Dict[str, Any] = {}
        if config_dict is not None:
            self.config.update(config_dict)
        if config_path:
            self.load_yaml(config_path)
        if kwargs:
            self.update(**kwargs)
    
    def load_yaml(self, path: str) -> None:
        """Load configuration from YAML file."""
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        with open(yaml_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)
            if yaml_config:
                self.config.update(yaml_config)
    
    def update(self, **kwargs) -> None:
        """Update configuration with new values."""
        self.config.update(kwargs)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key, supporting dot notation.
        
        Args:
            key: Configuration key (e.g., "model.lr" or "model")
            default: Default value if key not found
        
        Returns:
            Configuration value. If the value is a dict, returns a Config instance
            that supports dot-notation access via get() method.
        """
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                # If default is a dict, wrap it in Config
                if isinstance(default, dict) and not isinstance(default, Config):
                    return Config(config_dict=default)
                return default
        # If the final value is a dict, wrap it in Config for recursive support
        if isinstance(value, dict) and not isinstance(value, Config):
            return Config(config_dict=value)
        return value
    
    def __getitem__(self, key: str) -> Any:
        """Get configuration value using bracket notation."""
        return self.get(key)
    
    def __contains__(self, key: str) -> bool:
        """Check if configuration key exists."""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return False
        return True
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Set configuration value using bracket notation."""
        keys = key.split('.')
        config = self.config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return self.config.copy()
    
    @classmethod
    def from_args(cls, args: argparse.Namespace, config_path: Optional[str] = None) -> 'Config':
        """
        Create Config from argparse Namespace and optional YAML file.
        
        Args:
            args: argparse.Namespace object
            config_path: Optional path to YAML config file
        
        Returns:
            Config instance
        """
        config = cls(config_path=config_path)
        
        # Convert argparse namespace to dict and update config
        # Command-line arguments override YAML config
        args_dict = vars(args)
        # Filter out None values
        args_dict = {k: v for k, v in args_dict.items() if v is not None}
        config.update(**args_dict)
        
        return config
    
    @classmethod
    def merge_args(cls, config: 'Config', args: argparse.Namespace) -> 'Config':
        """
        Merge command-line arguments into existing config.
        Command-line arguments take precedence.
        
        Args:
            config: Existing Config instance
            args: argparse.Namespace object
        
        Returns:
            Updated Config instance
        """
        args_dict = vars(args)
        # Filter out None values and update config
        for key, value in args_dict.items():
            if value is not None:
                config[key] = value
        return config

