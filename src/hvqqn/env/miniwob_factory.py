from __future__ import annotations

from typing import Literal

import gymnasium
import miniwob
from miniwob.action import ActionSpaceConfig, ActionTypes
from miniwob.reward import get_binary_reward


RenderMode = Literal["human", "headless"]


def restricted_action_space_config() -> ActionSpaceConfig:
    """Return the DOM-grounded action space used by the first experiment."""
    return ActionSpaceConfig(
        action_types=[
            ActionTypes.CLICK_ELEMENT,
            ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD,
        ]
    )


def make_miniwob_env(
    task_id: str,
    *,
    render_mode: RenderMode = "headless",
    wait_ms: float = 0.0,
):
    """Create a MiniWoB++ env with binary rewards and the restricted action set."""
    gymnasium.register_envs(miniwob)
    return gymnasium.make(
        task_id,
        render_mode="human" if render_mode == "human" else None,
        action_space_config=restricted_action_space_config(),
        reward_processor=get_binary_reward,
        wait_ms=wait_ms,
    )
