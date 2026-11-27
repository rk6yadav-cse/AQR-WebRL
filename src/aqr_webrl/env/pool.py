"""A small pool of MiniWoB environments (one Chrome instance per task).

Multi-task training and evaluation on several tasks reuse one browser per task
instead of launching Chrome for every evaluation pass as v1.0 did.
"""
from __future__ import annotations

import logging

from hvqqn.env.miniwob_factory import make_miniwob_env
from aqr_webrl.env.perturbations import PerturbedEnv


class EnvPool:
    def __init__(self, render_mode: str = "headless"):
        self.render_mode = render_mode
        self._envs: dict[str, object] = {}

    def get(self, task_id: str, perturbation: str = "none") -> PerturbedEnv:
        env = self._envs.get(task_id)
        if env is None:
            env = make_miniwob_env(task_id, render_mode=self.render_mode)
            self._envs[task_id] = env
        return PerturbedEnv(env, perturbation)

    def close(self) -> None:
        for task_id, env in list(self._envs.items()):
            try:
                env.close()
            except Exception:  # pragma: no cover - browser teardown is best effort
                logging.warning("Failed to close environment for %s", task_id)
        self._envs.clear()

    def __enter__(self) -> "EnvPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def suppress_known_env_warnings() -> None:
    class _MiniwobDoneFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "which is already done" not in record.getMessage()

    warning_filter = _MiniwobDoneFilter()
    root = logging.getLogger()
    root.addFilter(warning_filter)
    for handler in root.handlers:
        handler.addFilter(warning_filter)
