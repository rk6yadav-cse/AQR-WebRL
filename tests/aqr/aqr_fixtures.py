"""Synthetic MiniWoB-like observations for browser-free AQR tests."""
from __future__ import annotations

import numpy as np


def _element(ref, parent, tag, text="", left=0.0, top=0.0, width=40.0, height=20.0, flags=(0, 0, 0, 1), value=""):
    return {
        "ref": ref,
        "parent": parent,
        "tag": tag,
        "text": text,
        "value": value,
        "id": "",
        "classes": "",
        "left": np.array([left], dtype=np.float32),
        "top": np.array([top], dtype=np.float32),
        "width": np.array([width], dtype=np.float32),
        "height": np.array([height], dtype=np.float32),
        "flags": np.array(flags, dtype=np.int8),
    }


def click_button_observation(target: str = "ONE", buttons=("ONE", "TWO", "THREE")):
    elements = [
        _element(1, 0, "body", width=160, height=210, flags=(0, 0, 0, 0)),
        _element(2, 1, "div", width=160, height=100, flags=(0, 0, 0, 0)),
    ]
    for offset, label in enumerate(buttons):
        elements.append(_element(3 + offset, 2, "button", label, left=5 + 45 * offset, top=40))
    return {
        "utterance": f'Click on the "{target}" button.',
        "fields": (("target", target),),
        "dom_elements": tuple(elements),
    }


def enter_text_observation(target: str = "Keli"):
    return {
        "utterance": f'Enter "{target}" into the text field and press Submit.',
        "fields": (("target", target),),
        "dom_elements": (
            _element(1, 0, "body", width=160, height=210, flags=(0, 0, 0, 0)),
            _element(2, 1, "div", width=160, height=80, flags=(0, 0, 0, 0)),
            _element(3, 2, "input_text", left=5, top=5, width=100),
            _element(4, 2, "button", "Submit", left=5, top=30, width=90, height=30),
        ),
    }
