"""Tests for algo_minigrid_colony.see().

    cd src && ../.venv/bin/python -m unittest test_algo_minigrid_colony -v
"""
import ast
import re
import sys
import types
import unittest

import gymnasium as gym
import minigrid  # noqa: F401  -- registers MiniGrid-* envs

from see_things import OBJECTS, COLORS


def _load_colony_without_llm():
    """Import colony.py with its <instantiate> placeholders read as None and the LLM pipeline
    replaced by a stub that fails if it is ever called."""
    src = open("colony.py").read()
    src = re.sub(r"<\s*instan\w*\s*>", "None", src)
    mod = types.ModuleType("colony")
    exec(compile(src, "colony.py", "exec"), mod.__dict__)

    def no_llm(*args, **kwargs):
        def call(*a, **k):
            raise AssertionError("see() called the LLM")
        return call
    mod.pipeline = no_llm
    sys.modules["colony"] = mod


_load_colony_without_llm()
import minigrid_colony  # noqa: E402
from algo_minigrid_colony import algo_minigrid_colony  # noqa: E402

LEVELS = ["MiniGrid-Empty-5x5-v0", "MiniGrid-DoorKey-5x5-v0", "MiniGrid-LavaGapS5-v0",
          "MiniGrid-MultiRoom-N2-S4-v0", "MiniGrid-FourRooms-v0", "MiniGrid-KeyCorridorS3R2-v0",
          "MiniGrid-Fetch-5x5-N2-v0", "MiniGrid-PutNear-6x6-N2-v0", "MiniGrid-LockedRoom-v0"]


def observations(level, seeds=10, steps=10, **env_kwargs):
    """Observations from a few seeds, each followed by some random moves."""
    env = gym.make(level, **env_kwargs)
    env.action_space.seed(0)
    for seed in range(seeds):
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            yield obs
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                break
    env.close()


def cell_at(image, vec):
    """The [object, color, state] cell that a [right, forward] vector from the agent points at."""
    n = len(image)
    return image[vec[0] + n // 2][(n - 1) - vec[1]]


class TestAlgoSee(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.colony = algo_minigrid_colony()

    def check_schema(self, things, image):
        n_things = len(things)
        for i, t in enumerate(things):
            self.assertEqual(len(t), 6)
            index, name, color, door, to_thing, others = t
            self.assertEqual(index, i)
            self.assertIn(color, COLORS)
            self.assertEqual(door != "none", name == "door")
            self.assertEqual(set(others), set(range(n_things)) - {i})

            # to_thing points at a cell that really holds this thing
            obj = OBJECTS[cell_at(image, to_thing)[0]]
            self.assertEqual(obj, "wall" if "wall" in name else name)

            # closest-pair distance is the same in both directions
            for j, v in others.items():
                back = things[j][5][i]
                self.assertEqual(abs(v[0]) + abs(v[1]), abs(back[0]) + abs(back[1]))

    def test_matches_see_system_example(self):
        """The worked example in SEE_SYSTEM gives exactly the reply written there."""
        text = minigrid_colony.SEE_SYSTEM
        image = ast.literal_eval(text.split("image: ")[1].split("\n")[0])
        reply = ast.literal_eval(text.split("reply:\n")[1].split("\n")[0])
        self.assertEqual(self.colony.see({"image": image, "direction": 0}), reply)

    def test_known_views(self):
        """Hand-checked views (object, color, door state, vector from the agent)."""
        expect = {
            ("MiniGrid-DoorKey-5x5-v0", 1): [("door", "yellow", "locked", [-1, 0]),
                                             ("key", "yellow", "none", [0, 1])],
            ("MiniGrid-LavaGapS5-v0", 0): [("lava", "red", "none", [0, 1]),
                                           ("lava", "red", "none", [1, 1]),
                                           ("goal", "green", "none", [2, 2])],
            ("MiniGrid-PutNear-6x6-N2-v0", 0): [("box", "purple", "none", [0, 2])],
            ("MiniGrid-MultiRoom-N2-S4-v0", 0): [],
        }
        for (level, seed), want in expect.items():
            with self.subTest(level=level):
                obs, _ = gym.make(level).reset(seed=seed)
                got = [tuple(t[1:5]) for t in self.colony.see(obs) if "wall" not in t[1]]
                self.assertEqual(got, [tuple(w) for w in want])

    def test_schema_on_many_levels(self):
        for level in LEVELS:
            for obs in observations(level):
                with self.subTest(level=level):
                    self.check_schema(self.colony.see(obs), obs["image"].tolist())

    def test_other_view_sizes(self):
        for n in (3, 5, 9):
            for obs in observations("MiniGrid-DoorKey-8x8-v0", seeds=5, agent_view_size=n):
                with self.subTest(view=n):
                    self.assertEqual(len(obs["image"]), n)
                    self.check_schema(self.colony.see(obs), obs["image"].tolist())

    def test_carried_object_is_at_agent(self):
        """In DoorKey-5x5 seed 1 the key is straight ahead; after pickup it is carried, at [0, 0]."""
        env = gym.make("MiniGrid-DoorKey-5x5-v0")
        env.reset(seed=1)
        obs, *_ = env.step(env.unwrapped.actions.pickup)
        keys = [t for t in self.colony.see(obs) if t[1] == "key"]
        self.assertEqual([k[4] for k in keys], [[0, 0]])


if __name__ == "__main__":
    unittest.main()
