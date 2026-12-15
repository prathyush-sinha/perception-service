"""Named remote calls for DAG tasks (Phase 7).

The DAG files only name the work (`hooks.call("train", ...)`); the Modal app that runs the
DAG registers what each name does (a Modal function's `.remote`). So a DAG file imports no
Modal code and parses anywhere (Airflow UI, tests), and a task fails loudly if it runs where
nothing was registered.
"""

from __future__ import annotations

from collections.abc import Callable

_REMOTE: dict[str, Callable] = {}


def register(name: str, fn: Callable) -> None:
    _REMOTE[name] = fn


def registered() -> list[str]:
    return sorted(_REMOTE)


def clear() -> None:
    _REMOTE.clear()


def call(name: str, *args, **kwargs):
    if name not in _REMOTE:
        raise RuntimeError(f"no remote step '{name}' registered (have: {registered()}); "
                           "run the DAG with `modal run modal_app/pipeline_airflow.py`")
    return _REMOTE[name](*args, **kwargs)
