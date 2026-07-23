"""Simple caching layer for embeddings and queries."""
import hashlib
import json
import os
from typing import Optional, Any
from pathlib import Path


class Cache:
    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: dict[str, Any] = {}

    def _get_key(self, prefix: str, content: str) -> str:
        hash_val = hashlib.md5(content.encode()).hexdigest()
        return f"{prefix}_{hash_val}"

    def get(self, prefix: str, content:  str) -> Optional[Any]:
        key = self._get_key(prefix, content)
        
        # Check memory cache first
        if key in self._memory_cache:
            return self._memory_cache[key]
        
        # Check disk cache
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file. exists():
            with open(cache_file, "r") as f:
                data = json.load(f)
                self._memory_cache[key] = data
                return data
        
        return None

    def set(self, prefix: str, content: str, value: Any) -> None:
        key = self._get_key(prefix, content)
        self._memory_cache[key] = value
        
        cache_file = self.cache_dir / f"{key}.json"
        with open(cache_file, "w") as f:
            json.dump(value, f)

    def clear(self) -> None:
        self._memory_cache.clear()
        for f in self.cache_dir.glob("*.json"):
            f.unlink()