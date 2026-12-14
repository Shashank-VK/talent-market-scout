"""Long-term memory: a LangGraph `InMemoryStore` that also persists to a JSON file.

Namespaces are `("users", <user_id>, "preferences")`, key `"scout"`. Intake reads the value
(currency, default country); export writes it after a completed run, so the next run by the same
user starts from those preferences (explicit request text still wins, see intake precedence).
The JSON file keeps them across CLI invocations and web-server restarts.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from langgraph.store.memory import InMemoryStore

log = logging.getLogger(__name__)


class JsonFileStore(InMemoryStore):
    def __init__(self, path: Path | str) -> None:
        super().__init__()
        self.path = Path(path)
        self._io = threading.Lock()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for row in data if isinstance(data, list) else []:
                super().put(tuple(row["namespace"]), str(row["key"]), dict(row["value"]))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("store file unreadable, starting empty: %s", type(e).__name__)

    def _dump(self) -> None:
        rows = []
        for ns in self.list_namespaces():
            for item in self.search(ns, limit=1000):
                if tuple(item.namespace) == tuple(ns):
                    rows.append({"namespace": list(item.namespace), "key": item.key, "value": item.value})
        with self._io:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(self.path)
            except OSError as e:
                log.warning("store write failed: %s", type(e).__name__)

    def put(self, namespace: tuple[str, ...], key: str, value: Any, *args: Any, **kwargs: Any) -> None:
        super().put(namespace, key, value, *args, **kwargs)
        self._dump()

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        super().delete(namespace, key)
        self._dump()


def default_store() -> JsonFileStore:
    from scout.settings import get_settings

    return JsonFileStore(Path(get_settings().scout_cache_dir) / "preferences.json")
