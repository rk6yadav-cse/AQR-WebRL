import unittest

import numpy as np
from miniwob.action import ActionTypes

from hvqqn.env.candidate_actions import generate_candidates


class CandidateActionTests(unittest.TestCase):
    def test_generates_click_and_typing_candidates(self):
        observation = {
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
                    "ref": 3,
                    "parent": 1,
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

        candidates = generate_candidates(observation)

        click_refs = {
            candidate.ref
            for candidate in candidates
            if candidate.action_type is ActionTypes.CLICK_ELEMENT
        }
        typing_candidates = [
            candidate
            for candidate in candidates
            if candidate.action_type is ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD
        ]

        self.assertEqual(click_refs, {2, 3})
        self.assertEqual(len(typing_candidates), 1)
        self.assertEqual(typing_candidates[0].ref, 2)
        self.assertEqual(typing_candidates[0].field_index, 0)


if __name__ == "__main__":
    unittest.main()
