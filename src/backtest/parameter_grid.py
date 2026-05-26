"""Parameter grid utilities for walk-forward optimization."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from typing import Any


class ParameterGrid:
    """Expand dotted-notation parameter grids and merge with base config."""

    def __init__(self, grid_config: dict[str, list[Any]]) -> None:
        self.grid_config = grid_config or {}

    def combinations(self) -> list[dict[str, Any]]:
        if not self.grid_config:
            return [{}]
        keys = list(self.grid_config.keys())
        value_lists = [self.grid_config[key] for key in keys]
        combos = []
        for values in product(*value_lists):
            combos.append({key: value for key, value in zip(keys, values)})
        return combos

    def merge_with_base_config(self, base_config: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        merged = deepcopy(base_config)
        for dotted_key, value in params.items():
            parts = dotted_key.split(".")
            cursor = merged
            for part in parts[:-1]:
                if part not in cursor or not isinstance(cursor[part], dict):
                    cursor[part] = {}
                cursor = cursor[part]
            cursor[parts[-1]] = value
        return merged
