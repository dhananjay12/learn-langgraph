# Essay Writer

The essay writer from the course *AI Agents in LangGraph* (the other course examples are in
[ai-agents-in-langgraph](../ai-agents-in-langgraph/)). It plans, researches, writes, critiques and
revises an essay in a loop, using web search ([Tavily](https://tavily.com)).

Unlike the research agent, the model doesn't choose the next step: the graph is a fixed pipeline of
specialised steps, each with its own prompt. They share one state with separate fields (`task`,
`plan`, `content`, `draft`, `critique`, `revision_number`, `max_revisions`) instead of a list of
messages.

```mermaid
graph TD;
    __start__([__start__]) --> planner;
    planner --> research_plan;
    research_plan --> generate;
    generate -.-> reflect;
    reflect --> research_critique;
    research_critique --> generate;
    generate -.-> __end__([__end__]);
```

| Step | What it does |
| --- | --- |
| `planner` | Writes an outline for the essay |
| `research_plan` | Asks the model for up to 3 search queries about the task (structured output into a `Queries` model), runs them with Tavily and stores the results in `content` |
| `generate` | Writes the essay from the task, the outline and all research so far |
| `reflect` | Grades the draft like a teacher and writes a critique |
| `research_critique` | Asks for search queries that help with the critique, runs them and adds the results to `content`, then goes back to `generate` |

`should_continue` stops once `max_revisions` drafts are written.

## Files

| File | What it is |
| --- | --- |
| [`essay_writer.py`](essay_writer.py) | Command-line version, from the notebook's cells: runs the graph and prints each step and the final essay |
| [`helper.py`](helper.py) | The course's `helper.py`: `ewriter` (the graph, pausing after every step) and `writer_gui` (the Gradio app) |
| [`essay_writer_gui.py`](essay_writer_gui.py) | Starts the GUI: the notebook's "Essay Writer Interface" cell as a script |

## Setup

```bash
cd essay-writer
uv sync
cp .env.example .env   # set OPENAI_API_KEY and TAVILY_API_KEY
```

| Variable | Required | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | OpenAI API key |
| `TAVILY_API_KEY` | yes | Tavily API key for web search |
| `OPENAI_MODEL` | no | Chat model to use (default `gpt-5.4-mini`) |
| `LANGSMITH_*` | no | Optional LangSmith tracing, as in the other examples |

## essay_writer.py: command line

```bash
uv run essay_writer.py
uv run essay_writer.py --task "Why is the sky blue?" --max-revisions 3
uv run essay_writer.py --model gpt-5.4
```

It prints the graph as Mermaid, then each step and the start of what it wrote, and finally the full
essay. The default topic is "What is the difference between LangChain and LangSmith?" and the
default is 2 drafts. A SQLite checkpointer (in memory) saves the state after every step.

### Changes from the notebook

- `Queries` uses `pydantic.BaseModel`; `langchain_core.pydantic_v1` no longer exists.
- `generate` receives the previous draft and the critique on revisions. In the notebook the
  critique only drove the extra research, and the writer never saw it, even though its prompt says
  to revise based on critique.
- `content` is read with `state.get(...)` (it isn't in the input) and copied before adding results,
  so the saved state isn't changed in place.
- `SqliteSaver.from_conn_string` is used in a `with` block.
- `temperature=0` is dropped, since some newer OpenAI models only accept the default temperature.

## essay_writer_gui.py: the course's GUI

```bash
uv run essay_writer_gui.py
uv run essay_writer_gui.py --model gpt-5.4
```

Then open http://127.0.0.1:7860. The app comes from the course's `helper.py`. `ewriter` compiles
the graph with `interrupt_after` on every step, and `writer_gui` drives it:

| Tab | What you can do |
| --- | --- |
| **Agent** | Enter a topic, **Generate Essay** (new thread) and **Continue Essay**. Shows the last and next node, thread, draft revision and step count, and the raw state in **Live Agent Output** |
| Agent → **Manage Agent** | **Interrupt After State**: the steps to pause after. **select thread**: switch between essays. **select step**: copy an earlier step's state to become the current one (time travel) |
| **Plan**, **Draft**, **Critique** | **Refresh** shows the current value; edit it and **Modify** saves it into the state (`update_state` with `as_node`) |
| **Research Content** | **Refresh** shows the collected search results |
| **StateSnapShots** | **Refresh** lists the thread's saved states, shortened |

Essays are kept in an in-memory SQLite database and are gone when the app stops.

### Changes to helper.py

`helper.py` is the course file as it is, apart from these lines (each marked `# CHANGED:` in the
code) needed for current package versions:

- `from pydantic import BaseModel` instead of `langchain_core.pydantic_v1`, which no longer exists.
- `ewriter(model=None)` takes the model to use (default `OPENAI_MODEL` or `gpt-5.4-mini`) instead of
  hard-coding `gpt-3.5-turbo`, and `temperature=0` is dropped.
- LangGraph renamed the checkpoint key `thread_ts` to `checkpoint_id`; the four places that read it
  use the new name. The variable names and dropdown labels still say `thread_ts`.
- Gradio 6 takes the theme in `launch()` instead of `gr.Blocks(theme=...)`.

## Format code

```bash
uv run isort essay_writer.py essay_writer_gui.py
uv run black essay_writer.py essay_writer_gui.py
```

`helper.py` is left out on purpose, so it stays as close to the course file as possible.
