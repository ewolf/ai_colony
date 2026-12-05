"""Run minigrid_colony.see() on a few MiniGrid levels and compare Qwen's reply with the
answer the SEE_SYSTEM rules give (computed exactly by reference_things below).

    ../.venv/bin/python try_see.py
"""
import re
import sys
import time
import types

import gymnasium as gym
import minigrid  # noqa: F401  -- registers MiniGrid-* envs
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX

LEVELS = [
    ("MiniGrid-Empty-5x5-v0", 0),
    ("MiniGrid-DoorKey-5x5-v0", 1),
    ("MiniGrid-LavaGapS5-v0", 0),
    ("MiniGrid-MultiRoom-N2-S4-v0", 0),
]

OBJ = {v: k for k, v in OBJECT_TO_IDX.items()}
COL = {v: k for k, v in COLOR_TO_IDX.items()}
DOOR = {v: k for k, v in STATE_TO_IDX.items()}
IGNORE = {OBJECT_TO_IDX["unseen"], OBJECT_TO_IDX["empty"], OBJECT_TO_IDX["floor"]}
SCAN = [(x, y) for x in range(7) for y in range(7)]  # x = 0..6, y = 0..6 within each x


def load_colony():
    """colony.py still has <instantiate> placeholders; load it with those read as None."""
    src = open("colony.py").read()
    src = re.sub(r"<\s*instan\w*\s*>", "None", src)
    mod = types.ModuleType("colony")
    exec(compile(src, "colony.py", "exec"), mod.__dict__)
    sys.modules["colony"] = mod


# ---------- reference answer: the SEE_SYSTEM rules, done exactly ----------

def vec(a, b):
    return [b[0] - a[0], a[1] - b[1]]  # [right, forward]


def dist(a, b):
    return abs(b[0] - a[0]) + abs(b[1] - a[1])


def closest_pair(A, B):
    best = None
    for a in A:          # A and B are in scan order, so the first minimum wins ties
        for b in B:
            if best is None or dist(a, b) < dist(*best):
                best = (a, b)
    return best


def reference_things(img):
    wall = OBJECT_TO_IDX["wall"]
    W = {c for c in SCAN if img[c[0]][c[1]][0] == wall}
    groups = []  # (sort_key, name, cells)

    for y in range(7):  # horizontal runs
        run = []
        for x in range(8):
            if x < 7 and (x, y) in W:
                run.append((x, y))
                continue
            if len(run) >= 2:
                groups.append(((SCAN.index(min(run)), 0), "horizontal wall", sorted(run)))
            run = []
    for x in range(7):  # vertical runs
        run = []
        for y in range(8):
            if y < 7 and (x, y) in W:
                run.append((x, y))
                continue
            if len(run) >= 2:
                groups.append(((SCAN.index(run[0]), 1), "vertical wall", run))
            run = []
    for c in SCAN:
        o = img[c[0]][c[1]][0]
        if o in IGNORE:
            continue
        if o == wall:
            x, y = c
            if not ({(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)} & W):
                groups.append(((SCAN.index(c), 0), "wall", [c]))
        else:
            groups.append(((SCAN.index(c), 0), OBJ[o], [c]))

    groups.sort(key=lambda g: g[0])
    agent = [(3, 6)]
    out = []
    for i, (_, name, cells) in enumerate(groups):
        x, y = cells[0]
        _, c, s = img[x][y]
        door = DOOR[s] if name == "door" else "none"
        to = vec(*closest_pair(agent, cells))
        others = {j: vec(*closest_pair(cells, g[2])) for j, g in enumerate(groups) if j != i}
        out.append([i, name, COL[c], door, to, others])
    return out


def rows(img):
    """Object-id grid printed row by row (y down), agent marked with A."""
    lines = ["      x=" + " ".join(str(x) for x in range(7))]
    for y in range(7):
        cells = ["A" if (x, y) == (3, 6) else str(img[x][y][0]) for x in range(7)]
        lines.append(f"  y={y}   " + " ".join(cells))
    return "\n".join(lines)


def main():
    load_colony()
    import minigrid_colony

    t = time.time()
    c = minigrid_colony.minigrid_colony()
    print(f"loaded {minigrid_colony.colony.LLM_MODEL} in {time.time() - t:.0f}s\n")

    for level, seed in LEVELS:
        env = gym.make(level)
        obs, _ = env.reset(seed=seed)
        img = obs["image"].tolist()
        print("=" * 100)
        print(f"{level}  seed={seed}  facing={minigrid_colony.DIRECTIONS[obs['direction']]}")
        print(rows(img))

        t = time.time()
        got = c.see(obs)
        took = time.time() - t
        want = reference_things(img)

        print(f"\n--- Qwen ({took:.0f}s) ---")
        if isinstance(got, list):
            for e in got:
                print(" ", e)
        else:
            print("  (not a parseable list)\n ", got)
        print("--- expected ---")
        for e in want:
            print(" ", e)
        print("match:", got == want, "\n")
        env.close()


if __name__ == "__main__":
    main()
