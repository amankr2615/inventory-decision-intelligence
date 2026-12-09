"""
Central configuration loader.

Responsibilities:
    1. Locate the project root.
    2. Load the centralized JSON configuration.
    3. Verify configuration integrity.
    4. Expose runtime parameters to other modules.
"""

from pathlib import Path
import hashlib
import json


# Resolve the project root relative to this Python file.
# This works independently of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def calculate_config_hash(payload):
    """
    Calculate a deterministic SHA-256 configuration hash.
    """

    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False
    )

    return hashlib.sha256(
        canonical_json.encode("utf-8")
    ).hexdigest()


def load_config(config_path=None, verify_hash=True):
    """
    Load and optionally verify the project configuration.

    Parameters
    ----------
    config_path : str or Path, optional
        Alternative configuration file.

    verify_hash : bool
        Whether to verify configuration integrity.

    Returns
    -------
    dict
        Validated configuration dictionary.
    """

    path = (
        Path(config_path)
        if config_path is not None
        else DEFAULT_CONFIG_PATH
    )

    # Resolve relative paths against the project root.
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration not found: {path}"
        )

    # Read the JSON configuration.
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # Ensure essential configuration groups exist.
    required_groups = {
        "metadata",
        "paths",
        "parameters",
        "sensitivity",
        "provenance",
        "experiment"
    }

    missing_groups = required_groups - set(config)

    if missing_groups:
        raise ValueError(
            f"Missing configuration groups: {missing_groups}"
        )

    # Verify that the configuration has not been
    # unintentionally modified.
    if verify_hash:

        stored_hash = config["metadata"].get(
            "config_hash"
        )

        if not stored_hash:
            raise ValueError(
                "Configuration hash is missing."
            )

        # Temporarily remove the hash before recalculation.
        config["metadata"].pop("config_hash")

        recalculated_hash = calculate_config_hash(config)

        # Restore the original hash.
        config["metadata"]["config_hash"] = stored_hash

        if stored_hash != recalculated_hash:
            raise ValueError(
                "Configuration integrity check failed."
            )

    return config


def load_parameters(config_path=None):
    """
    Return the runtime parameter dictionary.
    """

    config = load_config(config_path)

    return config["parameters"]


def resolve_project_path(path_key, config_path=None):
    """
    Resolve a configured path relative to the project root.
    """

    config = load_config(config_path)

    if path_key not in config["paths"]:
        raise KeyError(
            f"Unknown configured path: {path_key}"
        )

    return PROJECT_ROOT / config["paths"][path_key]