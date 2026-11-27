import gymnasium
import miniwob
from miniwob.action import ActionTypes


def main() -> None:
    gymnasium.register_envs(miniwob)

    env = gymnasium.make(
        "miniwob/click-test-2-v1",
        render_mode="human",
    )

    try:
        observation, info = env.reset(seed=42)

        print("Instruction:", observation["utterance"])
        print("Fields:", observation["fields"])
        print("DOM elements:", len(observation["dom_elements"]))

        target_element = None
        for element in observation["dom_elements"]:
            if element.get("text") == "ONE":
                target_element = element
                break

        if target_element is None:
            raise RuntimeError("Target button 'ONE' was not found in the DOM.")

        action = env.unwrapped.create_action(
            ActionTypes.CLICK_ELEMENT,
            ref=target_element["ref"],
        )

        observation, reward, terminated, truncated, info = env.step(action)

        print("Reward:", reward)
        print("Terminated:", terminated)
        print("Truncated:", truncated)

        if not terminated:
            raise RuntimeError("The correct click did not terminate the episode.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
