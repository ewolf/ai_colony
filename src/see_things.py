"""Turn a MiniGrid observation image into the list of "things" that SEE_SYSTEM asks the LLM for.

    things = see_things(obs["image"])
    -> [[index, object_name, color_name, door_state_name, [right, forward], {other_index: [right, forward]}], ...]

Rules (same as minigrid_colony.SEE_SYSTEM, but for any n x n view):
  - image is indexed image[x][y]; the agent is at (n // 2, n - 1), facing toward y = 0.
  - unseen, empty and floor cells are ignored.
  - a horizontal run of 2+ wall cells is one "horizontal wall"; a vertical run of 2+ is one
    "vertical wall"; a corner cell belongs to both. A wall cell with no wall neighbour is a "wall".
  - every other cell is its own thing. (A carried object shows up in the agent's own cell, at [0, 0].)
  - things are numbered by their first cell in scan order (x ascending, then y); on a tie the
    horizontal wall comes first.
  - vectors are [right, forward] in the agent's frame: from A to B = [Bx - Ax, Ay - By].
  - "closest" = smallest |right| + |forward|; ties go to the cell (or pair) first in scan order.
"""

OBJECTS = ["unseen", "empty", "wall", "floor", "door", "key", "ball", "box", "goal", "lava", "agent"]
COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]
DOOR_STATES = ["open", "closed", "locked"]
IGNORED = {"unseen", "empty", "floor"}


def _vec(a, b):
    """[right, forward] from cell a to cell b."""
    return [b[0] - a[0], a[1] - b[1]]


def _dist(a, b):
    return abs(b[0] - a[0]) + abs(b[1] - a[1])


def _closest_pair(A, B):
    """Closest (a, b) with a in A, b in B. A and B are in scan order, so the first minimum wins ties."""
    best, best_d = None, None
    for a in A:
        for b in B:
            d = _dist(a, b)
            if best_d is None or d < best_d:
                best, best_d = (a, b), d
    return best


def _runs(cells_in_line, walls):
    """Split one row or column of cells into maximal runs of 2+ consecutive wall cells."""
    runs, run = [], []
    for c in cells_in_line + [None]:  # None flushes the last run
        if c is not None and c in walls:
            run.append(c)
            continue
        if len(run) >= 2:
            runs.append(run)
        run = []
    return runs


def see_things(image):
    """image: n x n x 3 array or nested list, indexed image[x][y] = (object, color, door_state)."""
    img = image.tolist() if hasattr(image, "tolist") else image
    n = len(img)
    agent = (n // 2, n - 1)
    scan = [(x, y) for x in range(n) for y in range(n)]
    order = {c: i for i, c in enumerate(scan)}

    def obj(c):
        return OBJECTS[img[c[0]][c[1]][0]]

    walls = {c for c in scan if obj(c) == "wall"}
    groups = []  # (sort_key, object_name, cells in scan order)

    for y in range(n):
        for run in _runs([(x, y) for x in range(n)], walls):
            run.sort(key=order.get)
            groups.append(((order[run[0]], 0), "horizontal wall", run))
    for x in range(n):
        for run in _runs([(x, y) for y in range(n)], walls):
            groups.append(((order[run[0]], 1), "vertical wall", run))

    for c in scan:
        name = obj(c)
        if name in IGNORED:
            continue
        if name == "wall":
            x, y = c
            if not {(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)} & walls:
                groups.append(((order[c], 0), "wall", [c]))
        else:
            groups.append(((order[c], 0), name, [c]))

    groups.sort(key=lambda g: g[0])

    things = []
    for i, (_, name, cells) in enumerate(groups):
        x, y = cells[0]
        _, color, state = img[x][y]
        door = DOOR_STATES[state] if name == "door" else "none"
        to_thing = _vec(*_closest_pair([agent], cells))
        others = {j: _vec(*_closest_pair(cells, other)) for j, (_, _, other) in enumerate(groups) if j != i}
        things.append([i, name, COLORS[color], door, to_thing, others])
    return things


if __name__ == "__main__":
    # the worked example from SEE_SYSTEM
    Z, W, E, G = [0, 0, 0], [2, 5, 0], [1, 0, 0], [8, 1, 0]
    example = [[Z] * 7, [Z] * 7,
               [Z, Z, Z, W, W, W, W],
               [Z, Z, Z, W, E, E, E],
               [Z, Z, Z, W, E, E, E],
               [Z, Z, Z, W, G, E, E],
               [Z, Z, Z, W, W, W, W]]
    for t in see_things(example):
        print(t)
