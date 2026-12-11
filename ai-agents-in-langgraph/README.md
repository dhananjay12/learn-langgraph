# AI Agents in LangGraph

Examples from the course *AI Agents in LangGraph*, rewritten as plain Python scripts (instead of
Jupyter notebooks) and updated for current versions of LangGraph and LangChain. They build a
research assistant that answers questions with web search ([Tavily](https://tavily.com)), then add
persistence and human-in-the-loop to it.

The course's essay writer (plan, research, write, critique, revise, with a Gradio GUI) is in its
own project: [essay-writer](../essay-writer/).

Each file is a self-contained step that you run on its own with `uv run <file>.py`. All files
share the same dependencies and `.env`. To add a feature (for example human-in-the-loop), copy the
previous step to a new file and build on it.

| File | What it shows |
| --- | --- |
| [`research_agent.py`](research_agent.py) | The agent: a LangGraph `llm` → `action` loop that uses the model's native tool calling with Tavily search |
| [`persistent_agent.py`](persistent_agent.py) | The same agent with persistence: a SQLite checkpointer saves each conversation under a `thread_id`, plus token streaming |
| [`human_in_the_loop.py`](human_in_the_loop.py) | The persistent agent, paused before every tool call: approve, edit, time-travel, branch and fake tool results |
| [`agentic_search.py`](agentic_search.py) | Demo only: the same question through regular search (DuckDuckGo + scraping) and agentic search (Tavily) |

## Setup

```bash
cd ai-agents-in-langgraph
uv sync
cp .env.example .env   # set OPENAI_API_KEY and TAVILY_API_KEY
```

| Variable | Required | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | for `research_agent.py` | OpenAI API key |
| `TAVILY_API_KEY` | yes | Tavily API key for web search |
| `OPENAI_MODEL` | no | Chat model to use (default `gpt-5.4-mini`) |
| `LANGSMITH_*` | no | Optional LangSmith tracing, as in the other examples |

## research_agent.py: the tool-calling agent

The agent uses the model's **native tool calling**: the tools are bound to the model, and instead
of writing its actions as text that the code has to parse, it replies with structured tool calls
(name, arguments, id).

```mermaid
graph TD;
    __start__([__start__]) --> llm;
    llm -.-> action;
    action --> llm;
    llm -.-> __end__([__end__]);
```

1. **llm**: the model gets the system prompt and the message history. It either returns one or more
   tool calls or a final answer.
2. **exists_action**: if the last message has tool calls, go to **action**, otherwise end.
3. **action**: runs each tool call and adds its result as a `ToolMessage` with the call's id, then
   goes back to **llm**. The model can make several searches at once (in parallel) or in sequence.

If the model asks for a tool that does not exist, `action` doesn't fail: it returns
`"bad tool name, retry"` as the tool result, and the model tries again.

### Run

```bash
uv run research_agent.py "What is the weather in SF and LA?"

# Choose the OpenAI model for this run
uv run research_agent.py --model gpt-5.4 "What is the weather in SF and LA?"
```

The model is picked in this order: `--model` / `-m`, then `OPENAI_MODEL` from `.env`, then
`gpt-5.4-mini`. A stronger model handles multi-step questions (like the default one) better.

It prints the graph as Mermaid, each tool call, and the final answer. With no question it asks a
multi-step one: who won the 2024 Super Bowl, which state the team is based in, and that state's GDP.

### Changes from the original notebook

- `langchain-tavily`'s `TavilySearch` instead of the deprecated `TavilySearchResults` from
  `langchain-community`.
- The `add_messages` reducer instead of `operator.add`, as in the other examples.
- The model is chosen with `--model` or `OPENAI_MODEL` instead of being hard-coded.
- The question comes from the command line, and the graph is printed as Mermaid instead of a PNG
  (which needs Graphviz and IPython).

## persistent_agent.py: adding persistence

A copy of `research_agent.py` with one change to the agent: the graph is compiled with a
**checkpointer**.

```python
self.graph = builder.compile(checkpointer=checkpointer)
```

After every step LangGraph saves the graph's state (the message list) in SQLite, under a
`thread_id`. Every call now passes that id in its config:

```python
thread = {"configurable": {"thread_id": "1"}}
agent.graph.stream({"messages": [HumanMessage("What about in la?")]}, thread)
```

Calling the graph again with the same `thread_id` continues from the saved messages, so the agent
remembers the conversation. A new `thread_id` starts with an empty history. This is also what
human-in-the-loop builds on: a run can stop, and later continue from its saved state.

The script runs two demos:

1. **Conversation**: on thread `1` it asks "What is the weather in sf?", then "What about in la?",
   then "Which one is warmer?". The follow-ups only make sense because the thread remembers the
   earlier questions. Then it asks "Which one is warmer?" on thread `2`, which has no history, so
   the model doesn't know which cities are meant. At the end it reads thread 1's saved state with
   `get_state` and prints how many messages it holds.
2. **Token streaming**: `astream_events` prints the answer token by token as the model writes it
   (chunks separated by `|`). It is async, so it uses `AsyncSqliteSaver` instead of `SqliteSaver`.

### Run

```bash
uv run persistent_agent.py
uv run persistent_agent.py --model gpt-5.4

# Save checkpoints to a file instead of memory, so threads survive between runs
uv run persistent_agent.py --db checkpoints.sqlite
```

By default the checkpoints are kept in memory (`:memory:`) and are gone when the script ends.
`*.sqlite` files are git-ignored.

### Changes from the original notebook

- `langgraph-checkpoint-sqlite` provides both checkpointers. The async one is imported from
  `langgraph.checkpoint.sqlite.aio`, not `langgraph.checkpoint.aiosqlite`.
- `SqliteSaver.from_conn_string` and `AsyncSqliteSaver.from_conn_string` are context managers, so
  they are used in `with` / `async with` blocks (they no longer return a saver directly).
- `astream_events` uses `version="v2"`.
- The four repeated stream loops are one `ask()` function that prints the model's replies, and the
  async part actually runs (`asyncio.run`).
- As in `research_agent.py`: `TavilySearch`, `add_messages`, the bad-tool-name check and `--model`.

## human_in_the_loop.py: a human in the loop

A copy of `persistent_agent.py` that stops before every tool call so a human can step in. Two
changes to the agent:

- The graph is compiled with `interrupt_before=["action"]`. When the model asks for a tool, the run
  pauses before the `action` node, and the checkpointer saves the paused state. `get_state(thread).next`
  is `("action",)` while it waits, and `()` once the run has finished.
- A custom `reduce_messages` reducer **replaces** a message that has the same id as an existing one,
  and appends it otherwise. That is what makes editing work: you send back the model's message with
  the same id but changed tool calls, and it replaces the original instead of being added twice.
  (LangGraph's `add_messages` does the same; it's written out here to show how.)

```mermaid
graph TD;
    __start__([__start__]) --> llm;
    llm -.-> pause{{pause: human decides}};
    pause --> action;
    action --> llm;
    llm -.-> __end__([__end__]);
```

The script runs six demos, each on its own thread:

| # | Demo | Key call |
| --- | --- | --- |
| 1 | Run until the interrupt, look at the pending tool call, then continue | `graph.stream(None, thread)` continues a paused thread |
| 2 | Ask `proceed? (y/n)` in the terminal before every tool call; anything but `y` stops | loop while `get_state(thread).next` |
| 3 | Change the pending search query ("LA" → "Louisiana") before it runs | `graph.update_state(thread, values)` |
| 4 | Time travel: list every saved step of thread 3 and replay from the original tool call | `graph.get_state_history(thread)`, then `stream(None, old_state.config)` |
| 5 | Go back to that old step, change its query, and run a new branch (the old history is kept) | `update_state(old_state.config, values)` |
| 6 | Give the model a made-up tool result ("54 degree celcius") without running the tool | `update_state(..., as_node="action")` |

Demo 2 waits for you to type `y` or `n`.

### Run

```bash
uv run human_in_the_loop.py
uv run human_in_the_loop.py --model gpt-5.4
```

### Changes from the original notebook

- `SqliteSaver.from_conn_string` is used in a `with` block, and the agent is built inside it.
- The edited tool calls keep the name of the call the model made. The notebook hard-codes
  `tavily_search_results_json`, the old tool's name; `TavilySearch` is called `tavily_search`.
- Demo 4 picks the replay point by looking for the oldest state paused before `action`, instead of
  `states[-3]`, which depends on how many steps the run took.
- Instead of printing whole `StateSnapshot`s, `show_state` prints `next` and the pending tool calls,
  and `run` prints each node's message text.
- The `print(state)` debug line in `exists_action` is removed, and the bad-tool-name check from
  `research_agent.py` is kept.

## agentic_search.py: regular vs. agentic search

This file is only a demo. It doesn't use LangGraph or an LLM; it shows what each kind of search
gives back, so you can see why the agent above uses Tavily as its tool.

**Human vs. agent needs:** traditional search engines (like Google) format results visually for
humans (cards, images, summaries), whereas agentic search tools return dense, structured data (like
JSON) optimized for LLMs to process and reason over.

| | Regular search (DuckDuckGo) | Agentic search (Tavily) |
| --- | --- | --- |
| Built for | People looking at a results page | LLMs and agents |
| Returns | Links (URLs) | The relevant content itself, already extracted, and optionally a short answer |
| Your code must | Download each page, parse the HTML, strip menus and ads | Pass the result to the model |
| Result | Slow, noisy, breaks when a site blocks bots or changes its layout | One call, compact text or JSON ready for the model |

The script runs three steps:

1. **Tavily answer**: one call with `include_answer=True` searches and writes a short answer
   ("What is in Nvidia's new Blackwell GPU?").
2. **Regular search**: DuckDuckGo returns links for a weather question. The script downloads the
   first page, prints part of the raw HTML, then extracts the headings and paragraphs. If DuckDuckGo
   rate-limits the request, it falls back to two fixed weather.com links.
3. **Agentic search**: the same question through Tavily returns the content directly. When that
   content is JSON-like weather data, it is pretty-printed in colour.

### Run

```bash
uv run agentic_search.py                  # San Francisco
uv run agentic_search.py --city "London"
```

Only `TAVILY_API_KEY` is needed.

## Format code

```bash
uv run isort .
uv run black .
```
