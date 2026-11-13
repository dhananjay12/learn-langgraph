# Reflection Agent

A LangGraph reflection agent that improves a tweet through repeated rounds of self-critique and
revision. Based on the
[`project/reflection-agent`](https://github.com/emarco177/langgraph-course/tree/project/reflection-agent)
branch of langgraph-course. This copy uses [uv](https://docs.astral.sh/uv/) instead of Poetry.

## How it works

```mermaid
graph TD;
    __start__([__start__]) --> generate;
    generate -.-> reflect;
    generate -.-> __end__([__end__]);
    reflect --> generate;
```

1. **generate** – `generate_chain` writes a tweet for the user's request, or revises it based on critique.
2. **reflect** – `reflect_chain` critiques the latest tweet. The critique is added back as a
   `HumanMessage`, so the generator treats it as user feedback.
3. **loop** – `should_continue` routes back to `reflect` until the conversation has more than
   6 messages, then ends.

State is a `TypedDict` with a `messages` list; the `add_messages` reducer appends each node's output.

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | Builds the `StateGraph` (nodes, edges, loop condition), prints the graph and runs it on a sample tweet |
| `chains.py` | Prompts and LLM chains: `generate_chain` writes/revises a tweet, `reflect_chain` critiques it |

## Prerequisites

- Python 3.15 (the project uses the `python3` installed on your machine, pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (`brew install uv`)
- An OpenAI API key

## Setup

```bash
cd reflection-agent

# Create .venv and install all dependencies (including dev tools) from uv.lock
uv sync

# Configure environment variables
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

### Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | OpenAI API key |
| `OPENAI_MODEL` | no | Chat model to use (default `gpt-5.4-mini`) |
| `LANGSMITH_TRACING` | no | Set to `true` to send traces to [LangSmith](https://smith.langchain.com) |
| `LANGSMITH_API_KEY` | no | LangSmith Personal Access Token (Settings → API Keys) |
| `LANGSMITH_PROJECT` | no | LangSmith project name (default `default`) |
| `LANGSMITH_ENDPOINT` | no | Only for EU accounts: `https://eu.api.smith.langchain.com` |

## Run

```bash
uv run main.py
```

The script:

1. Prints the graph as Mermaid and ASCII.
2. Runs the agent on a sample tweet about LangChain tool calling: 4 generate and 3 reflect calls
   (7 LLM calls) until the conversation exceeds 6 messages.
3. Prints the final state: the full conversation of drafts and critiques.

## Format code

```bash
uv run isort .
uv run black .
```

## Managing dependencies

```bash
uv add <package>           # add a runtime dependency
uv add --dev <package>     # add a dev-only dependency
uv lock --upgrade && uv sync   # upgrade everything to the latest versions
```

## Dependencies

| Package | Purpose |
| --- | --- |
| `langgraph` | Graph-based agent orchestration |
| `langchain` | LLM application framework |
| `langchain-openai` | OpenAI chat model integration |
| `python-dotenv` | Load environment variables from `.env` |
| `grandalf` | Draw graphs as ASCII (`graph.get_graph().draw_ascii()`) |
| `black`, `isort` (dev) | Code formatting |
