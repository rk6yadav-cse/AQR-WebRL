"""Level-2 structured-transfer perturbations (plan section 3).

Each perturbation keeps the task's semantics (the same actions still succeed) while
changing interface details the agent should not depend on:

- ``shuffle_order``: permutes the order of DOM elements in the observation.
- ``geometry_shift``: per-episode translation and scaling of element geometry.
- ``paraphrase``: rewords the instruction (filler phrases, verb synonyms); task fields
  are untouched, so the target is unchanged.
- ``distractors``: injects inert, handler-free ``<span>`` elements with random words
  into the live page, which adds candidate actions and shifts the layout.
- ``combined``: all of the above.

Observation-level perturbations are applied to every observation in the episode with
parameters drawn once per episode. Distractors are injected in the browser right after
``reset`` (on MiniWoB's Selenium worker thread) and the observation is re-read, so no
environment interaction is spent. Whether a perturbation preserves solvability is
checked by the grounding audit: the rule-based agent should keep its success rate.
"""
from __future__ import annotations

import random
import re
from typing import Any

PERTURBATIONS = (
    "none",
    "shuffle_order",
    "geometry_shift",
    "paraphrase",
    "distractors",
    "combined",
)

_DISTRACTOR_WORDS = (
    "lorem", "ipsum", "dolor", "amet", "vitae", "nulla", "porta", "magna",
    "tellus", "fusce", "morbi", "augue", "felis", "risus", "donec", "etiam",
)
_PREFIXES = ("", "Please ", "Now, ", "Task: ", "Next, ")
_SUFFIXES = ("", " Thanks.", " Do it now.", " Be quick.")
_SYNONYMS = {"click": "press", "enter": "type", "select": "choose"}

_INJECT_JS = """
var area = document.getElementById('area') || document.body;
var words = arguments[0];
for (var i = 0; i < words.length; i++) {
  var span = document.createElement('span');
  span.textContent = words[i];
  span.className = 'aqr-distractor';
  span.style.display = 'inline-block';
  span.style.margin = '1px 3px';
  span.style.fontSize = '10px';
  area.appendChild(span);
}
return words.length;
"""


class PerturbedEnv:
    """Wraps a MiniWoB env and applies one perturbation consistently per episode."""

    def __init__(self, env, perturbation: str):
        if perturbation not in PERTURBATIONS:
            raise ValueError(f"Unknown perturbation '{perturbation}'. Known: {PERTURBATIONS}")
        self.env = env
        self.perturbation = perturbation
        self.unwrapped = env.unwrapped
        self._params: dict[str, Any] = {}

    def reset(self, seed: int):
        observation, info = self.env.reset(seed=seed)
        rng = random.Random(f"{self.perturbation}:{seed}")
        self._params = _sample_params(self.perturbation, rng)
        if self._params.get("distractors"):
            observation = _inject_distractors(self.env, self._params["distractors"]) or observation
        return self._transform(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._transform(observation), reward, terminated, truncated, info

    def _transform(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.perturbation == "none":
            return observation
        return apply_observation_perturbation(observation, self._params)


def _active(perturbation: str, name: str) -> bool:
    return perturbation == name or perturbation == "combined"


def _sample_params(perturbation: str, rng: random.Random) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if _active(perturbation, "shuffle_order"):
        params["shuffle_seed"] = rng.randrange(1 << 30)
    if _active(perturbation, "geometry_shift"):
        params["geometry"] = (
            rng.uniform(-20.0, 20.0),
            rng.uniform(-20.0, 20.0),
            rng.uniform(0.9, 1.1),
        )
    if _active(perturbation, "paraphrase"):
        prefix, suffix = rng.choice(_PREFIXES), rng.choice(_SUFFIXES)
        # Guarantee every perturbed episode actually differs from the original wording.
        swap_verbs = rng.random() < 0.5 or not (prefix or suffix)
        params["paraphrase"] = (prefix, suffix, swap_verbs)
    if _active(perturbation, "distractors"):
        params["distractors"] = [rng.choice(_DISTRACTOR_WORDS) for _ in range(rng.randint(2, 4))]
    return params


def apply_observation_perturbation(observation: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    result = dict(observation)
    elements = [dict(element) for element in observation.get("dom_elements", ())]
    if "geometry" in params:
        dx, dy, scale = params["geometry"]
        for element in elements:
            for key, shift in (("left", dx), ("top", dy), ("width", 0.0), ("height", 0.0)):
                if key in element:
                    element[key] = _scale_value(element[key], scale, shift)
    if "shuffle_seed" in params:
        random.Random(params["shuffle_seed"]).shuffle(elements)
    result["dom_elements"] = tuple(elements)
    if "paraphrase" in params:
        prefix, suffix, swap_verbs = params["paraphrase"]
        result["utterance"] = paraphrase(str(observation.get("utterance", "")), prefix, suffix, swap_verbs)
    return result


def paraphrase(utterance: str, prefix: str, suffix: str, swap_verbs: bool) -> str:
    text = utterance
    if swap_verbs:
        for word, synonym in _SYNONYMS.items():
            text = re.sub(
                rf"\b{word}\b",
                lambda match, s=synonym: s.capitalize() if match.group(0)[0].isupper() else s,
                text,
                flags=re.IGNORECASE,
            )
    if prefix and text:
        text = prefix + text[0].lower() + text[1:]
    return text + suffix


def _scale_value(value: Any, scale: float, shift: float):
    try:
        import numpy as np

        array = np.asarray(value, dtype=np.float32)
        return (array * scale + shift).astype(np.float32)
    except Exception:  # pragma: no cover - defensive for unexpected geometry types
        return value


def _inject_distractors(env, words: list[str]) -> dict[str, Any] | None:
    """Inject inert spans on the Selenium worker thread and re-read the observation."""
    instance = env.unwrapped.instance
    holder: list[Any] = [None]

    def _run(result: list[Any]) -> None:
        instance.driver.execute_script(_INJECT_JS, list(words))
        observation, _ = instance.get_observation(use_cached_fields=True)
        result[0] = observation

    instance.call(_run, holder)
    instance.wait()
    return holder[0]
