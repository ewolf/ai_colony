"""
"""
import ast
import re
import colony

DIRECTIONS = ["east", "south", "west", "north"]  # MiniGrid's state["direction"] 0..3

SEE_SYSTEM = """You are the eyes for an agent in a grid world.

Each cell of image holds three numbers: (object, color, door_state).

┌────────┬─────┬─────┬────────┬─────┬─────┬────────────┬─────┐
│ object │ id  │     │ color  │ id  │     │ door_state │ id  │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ unseen │ 0   │     │ red    │ 0   │     │ open       │ 0   │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ empty  │ 1   │     │ green  │ 1   │     │ closed     │ 1   │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ wall   │ 2   │     │ blue   │ 2   │     │ locked     │ 2   │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ floor  │ 3   │     │ purple │ 3   │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ door   │ 4   │     │ yellow │ 4   │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ key    │ 5   │     │ grey   │ 5   │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ ball   │ 6   │     │        │     │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ box    │ 7   │     │        │     │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ goal   │ 8   │     │        │     │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ lava   │ 9   │     │        │     │     │            │     │
├────────┼─────┼─────┼────────┼─────┼─────┼────────────┼─────┤
│ agent  │ 10  │     │        │     │     │            │     │
└────────┴─────┴─────┴────────┴─────┴─────┴────────────┴─────┘

The view is drawn from the agent's point of view, not the map's. The agent is always at the bottom middle, image[3][6], facing toward the top of the view. The array is indexed image[x][y], column first: x = 0..6 left to right, y = 0..6 top to bottom.

THINGS
Convert the image into things. Ignore empty, unseen and floor cells.
- Horizontally adjacent wall cells (same y, x next to each other) form one "horizontal wall".
- Vertically adjacent wall cells (same x, y next to each other) form one "vertical wall".
- A corner cell belongs to both walls that meet there. A wall cell touching no other wall cell is a "wall".
- Every other non-ignored cell is its own thing.
Number things 0, 1, 2, ... in the order of their first cell, scanning x = 0..6 and y = 0..6 within each x. If two things start on the same cell, the horizontal wall comes first.

VECTORS
Write every vector as [right, forward] in the agent's frame. From cell A to cell B:
  right = Bx - Ax, forward = Ay - By
So the vector from the agent to a cell (x, y) is [x - 3, 6 - y]: straight ahead is [0, 1], directly left is [-1, 0].
"Closest" means the smallest |right| + |forward|. On a tie, use the cell that comes first in scan order. Two things that share a cell are [0, 0] apart.

OUTPUT
Reply with one Python list and nothing else, one entry per thing:
[index, object_name, color_name, door_state_name, to_thing, {other_index: thing_to_other, ...}]
- object_name: "horizontal wall", "vertical wall", "wall", or the object name from the table, e.g. "goal".
- color_name: the color name from the table.
- door_state_name: "open", "closed" or "locked" for a door, "none" for anything else.
- to_thing: vector from the agent to the thing's closest cell.
- thing_to_other: vector from this thing's cell to the other thing's cell, for the closest pair of cells. Include every other thing.
If there are no things, reply [].

EXAMPLE
facing: east
image: [[[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]],[[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]],[[0,0,0],[0,0,0],[0,0,0],[2,5,0],[2,5,0],[2,5,0],[2,5,0]],[[0,0,0],[0,0,0],[0,0,0],[2,5,0],[1,0,0],[1,0,0],[1,0,0]],[[0,0,0],[0,0,0],[0,0,0],[2,5,0],[1,0,0],[1,0,0],[1,0,0]],[[0,0,0],[0,0,0],[0,0,0],[2,5,0],[8,1,0],[1,0,0],[1,0,0]],[[0,0,0],[0,0,0],[0,0,0],[2,5,0],[2,5,0],[2,5,0],[2,5,0]]]
reply:
[[0, "horizontal wall", "grey", "none", [0, 3], {1: [0, 0], 2: [0, -1], 3: [0, 0]}], [1, "vertical wall", "grey", "none", [-1, 0], {0: [0, 0], 2: [3, 0], 3: [4, 0]}], [2, "goal", "green", "none", [2, 2], {0: [0, 1], 1: [-3, 0], 3: [1, 0]}], [3, "vertical wall", "grey", "none", [3, 0], {0: [0, 0], 1: [-4, 0], 2: [-1, 0]}]]
"""


def parse_list_reply(reply):
    """Pull a Python list out of an LLM reply, or return None if there isn't one.

    Copes with a <think>...</think> block before the answer, a ```python code fence,
    and prose around the list. Parsed as Python, not JSON, so int dict keys stay ints.
    """
    text = reply.split("</think>")[-1].strip()
    text = re.sub(r"^```\w*\s*|\s*```$", "", text).strip()
    candidates = [text]
    start, end = text.find("["), text.rfind("]")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = ast.literal_eval(candidate)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(value, list):
            return value
    return None


class minigrid_colony(colony.colony):
    def __init__(self):
        super().__init__()

    def see(self, state):
        """Ask self.LLM to turn the observation into a list of things (format in SEE_SYSTEM).

        Returns the parsed list, or the raw reply string if the model's output isn't a valid list.
        """
        img = state["image"].tolist()
        user = (f"facing: {DIRECTIONS[state['direction']]}\n"
                f"image: {str(img).replace(' ', '')}")
        reply = self.prompt(user, system=SEE_SYSTEM, max_new_tokens=512)
        things = parse_list_reply(reply)
        return reply if things is None else things

    def act(self, state):
        things = self.see(state)

        # TODO: use these things to update or fill attention channels
        
        # TODO: choose an action (0-6) from `things` and return it
