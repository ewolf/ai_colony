# ai_colony

An early experiment in building an agent as a **colony** of parts (perception, attention channels, short-term and
long-term memory) wrapped around a small local language model, tested in [MiniGrid](https://github.com/Farama-Foundation/Minigrid)
grid worlds.

**Status: early work in progress.** The first piece being built is **perception**: turning MiniGrid's raw view into
a list of things the agent can reason about. Attention, memory and action choice are still placeholders, so the
agent doesn't play levels yet.

## The perception step

MiniGrid gives the agent a 7×7 grid of `(object, color, door_state)` numbers. `see()` turns that into a list of
things, each with:

- a name, such as "horizontal wall" or "goal"
- its color and door state
- a vector from the agent to the thing
- vectors from the thing to every other thing

There are two versions of `see()`:

| Class | How it sees |
|---|---|
| `minigrid_colony` | Asks the LLM ([Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), about 1 GB) to describe the grid, using a detailed prompt with a worked example |
| `algo_minigrid_colony` | Works out the same list exactly, with code (`see_things.py`) |

The algorithmic version is the reference answer. The `try_see*.py` scripts run the LLM version on a few levels and
compare its replies with that reference, to see how well a small model can do the job.

## Files

| File | What it is |
|---|---|
| `src/colony.py` | Base class: loads the LLM and sends prompts. Attention and memory slots are placeholders. |
| `src/minigrid_colony.py` | The MiniGrid agent with an LLM-based `see()`, and a parser that pulls the list out of the model's reply |
| `src/algo_minigrid_colony.py` | The same agent with an exact, algorithmic `see()` |
| `src/see_things.py` | The algorithm that turns a MiniGrid view into the list of things |
| `src/runner.py` | Runs a colony through a MiniGrid level |
| `src/try_see.py`, `src/try_see_qwen3.py` | Compare the LLM's perception with the exact answer |
| `src/test_*.py` | Unit tests |

## Running

Needs Python with `gymnasium`, `minigrid` and `transformers` (plus `torch`) installed.

```bash
cd src
python -m unittest test_algo_minigrid_colony -v   # tests the algorithmic see(); no LLM needed
python try_see.py                                 # downloads Qwen on first run
```

## License

Artistic License 2.0. See [LICENSE](LICENSE).
