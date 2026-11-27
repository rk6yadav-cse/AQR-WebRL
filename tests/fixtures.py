from __future__ import annotations

import numpy as np


def fake_observation():
    return {
        "utterance": 'Enter "Keli" into the text field and press Submit.',
        "fields": (("target", "Keli"),),
        "dom_elements": (
            {
                "ref": 1,
                "parent": 0,
                "tag": "body",
                "text": "",
                "value": "",
                "left": np.array([0.0], dtype=np.float32),
                "top": np.array([0.0], dtype=np.float32),
                "width": np.array([160.0], dtype=np.float32),
                "height": np.array([210.0], dtype=np.float32),
                "flags": np.array([0, 0, 0, 0], dtype=np.int8),
            },
            {
                "ref": 2,
                "parent": 1,
                "tag": "div",
                "text": "",
                "value": "",
                "left": np.array([0.0], dtype=np.float32),
                "top": np.array([0.0], dtype=np.float32),
                "width": np.array([160.0], dtype=np.float32),
                "height": np.array([80.0], dtype=np.float32),
                "flags": np.array([0, 0, 0, 0], dtype=np.int8),
            },
            {
                "ref": 3,
                "parent": 2,
                "tag": "input_text",
                "text": "",
                "value": "",
                "left": np.array([5.0], dtype=np.float32),
                "top": np.array([5.0], dtype=np.float32),
                "width": np.array([100.0], dtype=np.float32),
                "height": np.array([20.0], dtype=np.float32),
                "flags": np.array([0, 0, 0, 1], dtype=np.int8),
            },
            {
                "ref": 4,
                "parent": 2,
                "tag": "button",
                "text": "Submit",
                "value": "",
                "left": np.array([5.0], dtype=np.float32),
                "top": np.array([30.0], dtype=np.float32),
                "width": np.array([90.0], dtype=np.float32),
                "height": np.array([30.0], dtype=np.float32),
                "flags": np.array([0, 0, 0, 1], dtype=np.int8),
            },
        ),
    }
