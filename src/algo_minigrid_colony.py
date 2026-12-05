"""
A minigrid_colony whose see() calculates the things list with an algorithm (see_things)
instead of prompting self.LLM. Same output as minigrid_colony.see() is asked to produce.
"""
import minigrid_colony
from see_things import see_things


class algo_minigrid_colony(minigrid_colony.minigrid_colony):
    def __init__(self):
        super().__init__()

    def see(self, state):
        """Return the things list for state["image"] (format in minigrid_colony.SEE_SYSTEM)."""
        return see_things(state["image"])
