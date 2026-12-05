"""Tests for minigrid_colony.see(), the LLM version.

Most tests replace self.prompt with a fake, so they check how see() builds the prompt and
reads the reply, without loading or running the model:

    cd src && ../.venv/bin/python -m unittest test_minigrid_colony_see -v

test_real_llm_matches_algorithm runs the real model and is skipped unless RUN_LLM_TESTS=1.
"""
import ast
import os
import re
import sys
import types
import unittest

import gymnasium as gym
import minigrid  # noqa: F401  -- registers MiniGrid-* envs
import numpy as np

from see_things import see_things, OBJECTS, COLORS, DOOR_STATES

RUN_LLM = os.environ.get("RUN_LLM_TESTS") == "1"


def _load_colony(stub_llm):
    """Import colony.py with its <instantiate> placeholders read as None.
    With stub_llm, the LLM pipeline is replaced by a stub that fails if called."""
    src = open("colony.py").read()
    src = re.sub(r"<\s*instan\w*\s*>", "None", src)
    mod = types.ModuleType("colony")
    exec(compile(src, "colony.py", "exec"), mod.__dict__)
    if stub_llm:
        def no_llm(*args, **kwargs):
            def call(*a, **k):
                raise AssertionError("the real LLM was called")
            return call
        mod.pipeline = no_llm
    sys.modules["colony"] = mod


_load_colony(stub_llm=not RUN_LLM)
import minigrid_colony  # noqa: E402
from minigrid_colony import SEE_SYSTEM, DIRECTIONS  # noqa: E402

EXAMPLE_IMAGE = ast.literal_eval(SEE_SYSTEM.split("image: ")[1].split("\n")[0])
EXAMPLE_REPLY_TEXT = SEE_SYSTEM.split("reply:\n")[1].split("\n")[0]
EXAMPLE_REPLY = ast.literal_eval(EXAMPLE_REPLY_TEXT)


def obs_from(level, seed):
    env = gym.make(level)
    obs, _ = env.reset(seed=seed)
    env.close()
    return obs


class FakePrompt:
    """Stands in for colony.prompt: records each call and returns a canned reply."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, user, system=None, history=None, max_new_tokens=64, temperature=None):
        self.calls.append(dict(user=user, system=system, history=history,
                               max_new_tokens=max_new_tokens, temperature=temperature))
        return self.reply


class SeeTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.colony = minigrid_colony.minigrid_colony()

    def see_with(self, reply, state):
        fake = FakePrompt(reply)
        self.colony.prompt = fake
        try:
            return self.colony.see(state), fake.calls
        finally:
            del self.colony.prompt  # back to the class's real prompt()


class TestSeePrompt(SeeTestBase):
    """What see() sends to the LLM."""

    def test_calls_prompt_once_with_see_system(self):
        _, calls = self.see_with("[]", obs_from("MiniGrid-Empty-5x5-v0", 0))
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["system"], SEE_SYSTEM)
        self.assertIsNone(calls[0]["history"])

    def test_leaves_room_for_a_long_reply(self):
        """The SEE_SYSTEM example reply alone is ~200 tokens; 64 (prompt()'s default) would cut it off."""
        _, calls = self.see_with("[]", obs_from("MiniGrid-Empty-5x5-v0", 0))
        self.assertGreaterEqual(calls[0]["max_new_tokens"], 512)

    def test_user_message_has_facing_then_image(self):
        for direction, name in enumerate(DIRECTIONS):
            with self.subTest(direction=direction):
                state = obs_from("MiniGrid-Empty-5x5-v0", 0)
                state["direction"] = direction
                _, calls = self.see_with("[]", state)
                lines = calls[0]["user"].split("\n")
                self.assertEqual(len(lines), 2)
                self.assertEqual(lines[0], f"facing: {name}")
                self.assertTrue(lines[1].startswith("image: "))

    def test_directions_match_minigrid(self):
        """MiniGrid: 0 = right/east, 1 = down/south, 2 = left/west, 3 = up/north."""
        self.assertEqual(DIRECTIONS, ["east", "south", "west", "north"])

    def test_image_is_sent_exactly_and_compactly(self):
        for level, seed in [("MiniGrid-DoorKey-5x5-v0", 1), ("MiniGrid-LavaGapS5-v0", 0)]:
            with self.subTest(level=level):
                state = obs_from(level, seed)
                _, calls = self.see_with("[]", state)
                image_text = calls[0]["user"].split("image: ", 1)[1]
                self.assertNotIn(" ", image_text)
                self.assertEqual(ast.literal_eval(image_text), state["image"].tolist())

    def test_image_is_in_the_same_form_as_the_example(self):
        """The user message image should look like the one in SEE_SYSTEM's example."""
        state = {"image": np.array(EXAMPLE_IMAGE, dtype=np.uint8), "direction": 0}
        _, calls = self.see_with("[]", state)
        example_image_text = SEE_SYSTEM.split("image: ")[1].split("\n")[0]
        self.assertEqual(calls[0]["user"], f"facing: east\nimage: {example_image_text}")


class TestSeeReply(SeeTestBase):
    """How see() reads what the LLM sends back."""

    def setUp(self):
        self.state = {"image": np.array(EXAMPLE_IMAGE, dtype=np.uint8), "direction": 0}

    def test_parses_a_list_reply(self):
        things, _ = self.see_with(EXAMPLE_REPLY_TEXT, self.state)
        self.assertEqual(things, EXAMPLE_REPLY)

    def test_int_dict_keys_survive_parsing(self):
        """JSON would turn {1: ...} into {"1": ...}; see() must keep int keys."""
        things, _ = self.see_with(EXAMPLE_REPLY_TEXT, self.state)
        self.assertTrue(all(isinstance(k, int) for t in things for k in t[5]))

    def test_empty_list_reply(self):
        things, _ = self.see_with("[]", self.state)
        self.assertEqual(things, [])

    def test_unparseable_reply_comes_back_as_text(self):
        for reply in ["I see a wall.", "", "[[0, 'goal', 'green'",  # prose, nothing, cut off
                      "There is a [wall] ahead.", "42", "{0: 1}"]:  # bracketed word, not a list
            with self.subTest(reply=reply):
                things, _ = self.see_with(reply, self.state)
                self.assertEqual(things, reply)

    def test_reply_in_code_fence(self):
        """Models often wrap answers in ```python ... ```."""
        things, _ = self.see_with(f"```python\n{EXAMPLE_REPLY_TEXT}\n```", self.state)
        self.assertEqual(things, EXAMPLE_REPLY)

    def test_reply_with_text_around_the_list(self):
        """'Here are the things: [...]' -- the list is pulled out of the prose."""
        things, _ = self.see_with(f"Here are the things:\n{EXAMPLE_REPLY_TEXT}", self.state)
        self.assertEqual(things, EXAMPLE_REPLY)

    def test_fenced_list_after_thinking(self):
        reply = f"<think>let me scan [x] columns</think>\n```\n{EXAMPLE_REPLY_TEXT}\n```"
        things, _ = self.see_with(reply, self.state)
        self.assertEqual(things, EXAMPLE_REPLY)

    def test_qwen3_thinking_is_ignored(self):
        """Thinking models put their reasoning in <think>...</think> before the answer."""
        things, _ = self.see_with(f"<think>walls first...</think>\n\n{EXAMPLE_REPLY_TEXT}", self.state)
        self.assertEqual(things, EXAMPLE_REPLY)


class TestSeeSystemPrompt(unittest.TestCase):
    """SEE_SYSTEM's worked example has to be right, or it teaches the model the wrong thing."""

    def test_example_image_is_a_valid_view(self):
        self.assertEqual(len(EXAMPLE_IMAGE), 7)
        for column in EXAMPLE_IMAGE:
            self.assertEqual(len(column), 7)
            for o, c, s in column:
                self.assertLess(o, len(OBJECTS))
                self.assertLess(c, len(COLORS))
                self.assertLess(s, len(DOOR_STATES))

    def test_example_reply_is_the_correct_answer(self):
        self.assertEqual(see_things(EXAMPLE_IMAGE), EXAMPLE_REPLY)

    def test_example_reply_is_one_line(self):
        """see() and these tests read the example reply as the single line after 'reply:'."""
        self.assertTrue(EXAMPLE_REPLY_TEXT.startswith("[") and EXAMPLE_REPLY_TEXT.endswith("]"))


@unittest.skipUnless(RUN_LLM, "set RUN_LLM_TESTS=1 to run the real model (slow)")
class TestSeeWithRealLLM(SeeTestBase):
    """Runs self.LLM for real and compares with the algorithm's answer. Expect this to fail
    with Qwen2.5-0.5B: it tends to copy the worked example."""

    LEVELS = [("MiniGrid-DoorKey-5x5-v0", 1), ("MiniGrid-LavaGapS5-v0", 0),
              ("MiniGrid-MultiRoom-N2-S4-v0", 0)]

    def test_real_llm_matches_algorithm(self):
        for level, seed in self.LEVELS:
            with self.subTest(level=level):
                state = obs_from(level, seed)
                self.assertEqual(self.colony.see(state), see_things(state["image"]))


if __name__ == "__main__":
    unittest.main()
