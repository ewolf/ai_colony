"""Can Qwen3-4B (thinking mode) read a MiniGrid view if we make the format easy?

Simplified task compared with minigrid_colony.SEE_SYSTEM:
  - input is a labelled grid of names (rows = forward distance, columns = right offset)
  - output is only the non-wall objects and their [right, forward] vector from the agent
  - the worked example comes from a level that is not in the test set

    ../.venv/bin/python try_see_qwen3.py [model_id]
"""
import ast
import re
import sys
import time

import gymnasium as gym
import minigrid  # noqa: F401
import torch
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B"
LEVELS = [
    ("MiniGrid-DoorKey-5x5-v0", 1),
    ("MiniGrid-LavaGapS5-v0", 0),
    ("MiniGrid-PutNear-6x6-N2-v0", 0),
    ("MiniGrid-MultiRoom-N2-S4-v0", 0),
]
EXAMPLE_LEVEL = ("MiniGrid-Fetch-5x5-N2-v0", 0)

OBJ = {v: k for k, v in OBJECT_TO_IDX.items()}
COL = {v: k for k, v in COLOR_TO_IDX.items()}
DOOR = {v: k for k, v in STATE_TO_IDX.items()}


def cell_name(o, c, s):
    name = OBJ[o]
    if name == "unseen":
        return "?"
    if name in ("empty", "floor"):
        return "."
    if name == "wall":
        return "wall"
    if name == "door":
        return f"{DOOR[s]}-{COL[c]}-door"
    return f"{COL[c]}-{name}"


def grid_text(img):
    """Rows from far (forward 6) to near (forward 0); columns right -3..+3. Agent = YOU."""
    w = 20
    lines = ["right:     " + "".join(f"{r:+d}".ljust(w) for r in range(-3, 4))]
    for y in range(7):
        cells = []
        for x in range(7):
            cells.append("YOU" if (x, y) == (3, 6) else cell_name(*img[x][y]))
        lines.append(f"forward {6 - y}: " + "".join(c.ljust(w) for c in cells))
    return "\n".join(lines)


def reference(img):
    """Correct answer: every non-wall object, far rows first, left to right."""
    out = []
    for y in range(7):
        for x in range(7):
            if (x, y) == (3, 6):
                continue
            o, c, s = img[x][y]
            name = OBJ[o]
            if name in ("unseen", "empty", "floor", "wall"):
                continue
            door = DOOR[s] if name == "door" else "none"
            out.append([name, COL[c], door, [x - 3, 6 - y]])
    return out


def obs_for(level, seed):
    env = gym.make(level)
    obs, _ = env.reset(seed=seed)
    env.close()
    return obs["image"].tolist()


ex_img = obs_for(*EXAMPLE_LEVEL)
SYSTEM = f"""You are the eyes for an agent in a grid world. You get the agent's 7x7 view as a grid of cell names.

The agent is YOU, at right 0, forward 0, facing up the grid (toward larger forward).
Each column is labelled with its "right" offset (negative = to the agent's left) and each row with its "forward" distance.
Cell names: "?" = cannot see, "." = empty floor, "wall" = wall, "COLOR-OBJECT" = an object such as "blue-key",
and doors are "STATE-COLOR-door" such as "locked-yellow-door".

List every cell that holds something other than ?, . , wall or YOU. For each one give
[object, color, door_state, [right, forward]]
where door_state is "open", "closed" or "locked" for a door and "none" otherwise, and right/forward are read from the row and column labels.
Go through the rows from the top (largest forward) to the bottom, left to right within a row.
Reply with one Python list and nothing else. If there are no such cells, reply [].

EXAMPLE
{grid_text(ex_img)}
reply:
{reference(ex_img)}"""


def main():
    t = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    torch.manual_seed(0)
    print(f"loaded {MODEL} in {time.time() - t:.0f}s  threads={torch.get_num_threads()}\n", flush=True)
    print("SYSTEM PROMPT:\n" + SYSTEM + "\n", flush=True)

    score = 0
    for level, seed in LEVELS:
        img = obs_for(level, seed)
        user = grid_text(img)
        print("=" * 110)
        print(f"{level} seed={seed}\n{user}", flush=True)

        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        t = time.time()
        out = model.generate(**ids, max_new_tokens=6000, do_sample=True,
                             temperature=0.6, top_p=0.95, top_k=20)  # Qwen3 thinking-mode settings
        new = out[0][ids["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        took = time.time() - t

        answer = text.split("</think>")[-1].strip()
        thinking = len(text) - len(answer)
        m = re.search(r"\[.*\]", answer, re.S)
        try:
            got = ast.literal_eval(m.group(0)) if m else None
        except (ValueError, SyntaxError):
            got = None
        want = reference(img)
        ok = got is not None and sorted(map(str, got)) == sorted(map(str, want))
        score += ok

        print(f"\n--- {MODEL}: {len(new)} tokens ({thinking} chars thinking) in {took:.0f}s, "
              f"{len(new) / took:.1f} tok/s ---")
        print(answer if got is None else "\n".join(f"  {e}" for e in got) or "  []")
        print("--- expected ---")
        print("\n".join(f"  {e}" for e in want) or "  []")
        print("match:", ok, "\n", flush=True)

    print(f"SCORE {score}/{len(LEVELS)}")


if __name__ == "__main__":
    main()
