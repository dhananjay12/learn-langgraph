# learn-langgraph

Examples for learning [LangGraph](https://langchain-ai.github.io/langgraph/). Each example is a
standalone [uv](https://docs.astral.sh/uv/) project in its own folder, with its own README.

## Examples

| Folder | Description |
| --- | --- |
| [reflection-agent](reflection-agent/) | Reflection agent that generates output and critiques/improves it in a loop |
| [ai-agents-in-langgraph](ai-agents-in-langgraph/) | Examples from the *AI Agents in LangGraph* course: a tool-calling research agent with Tavily search, persistence and human-in-the-loop |
| [essay-writer](essay-writer/) | The essay writer from the *AI Agents in LangGraph* course: plan, research, write, critique and revise, with the course's Gradio GUI |

## Running an example

```bash
cd <example-folder>
uv sync
cp .env.example .env   # add your API keys
uv run main.py   # ai-agents-in-langgraph: see its README for the scripts
```

See each example's README for details.
