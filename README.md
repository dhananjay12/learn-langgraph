# learn-langgraph

Examples for learning [LangGraph](https://langchain-ai.github.io/langgraph/). Each example is a
standalone [uv](https://docs.astral.sh/uv/) project in its own folder, with its own README.

## Examples

| Folder | Description |
| --- | --- |
| [reflection-agent](reflection-agent/) | Reflection agent that generates output and critiques/improves it in a loop |

## Running an example

```bash
cd <example-folder>
uv sync
cp .env.example .env   # add your API keys
uv run main.py
```

See each example's README for details.
