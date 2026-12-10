"""The research agent from research_agent.py, extended with persistence.

    llm --(tool calls?)--> action --> llm ...
    llm --(no tool calls)--> END

The graph is the same. What's new is a checkpointer: after every step,
LangGraph saves the graph's state (the message list) in SQLite, under a
thread_id. Calling the graph again with the same thread_id continues from the
saved state, so the agent remembers the conversation. A different thread_id
starts with an empty history.

The demo has two parts:
1. Conversation: three questions on thread 1 that build on each other, then
   the last one again on thread 2, which has no history.
2. Token streaming: the answer printed token by token with astream_events,
   which needs the async checkpointer.

Run: uv run persistent_agent.py
     uv run persistent_agent.py --model gpt-5.4
     uv run persistent_agent.py --db checkpoints.sqlite   # keep threads between runs
"""

import argparse
import asyncio
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv

# Load API keys from .env before creating the model and the search tool.
load_dotenv()

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

PROMPT = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")


# The state passed between the graph's nodes. Each node returns new messages,
# and add_messages appends them to the list instead of replacing it, so the
# list holds the whole conversation. With a checkpointer, this list is also
# what gets saved for each thread.
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# Wraps the graph so the same agent can be built with any model, tools, system
# prompt and checkpointer.
class Agent:

    def __init__(
        self,
        model: BaseChatModel,
        tools: list[BaseTool],
        checkpointer: BaseCheckpointSaver,
        system: str = "",
    ):
        self.system = system
        # Look up tools by name, because a tool call only gives the tool's name.
        self.tools = {t.name: t for t in tools}
        # bind_tools sends the tools' names and argument schemas with every
        # request, so the model can answer with structured tool calls.
        self.model = model.bind_tools(tools)

        builder = StateGraph(AgentState)
        builder.add_node("llm", self.call_model)
        builder.add_node("action", self.take_action)
        # Always start by asking the model.
        builder.add_edge(START, "llm")
        # After the model answers: run the tools if it asked for any, otherwise
        # its message is the final answer and the run ends.
        builder.add_conditional_edges(
            "llm", self.exists_action, {True: "action", False: END}
        )
        # Tool results always go back to the model, which decides what's next.
        builder.add_edge("action", "llm")
        # NEW: the checkpointer saves the state after every step. Every call to
        # the graph must now pass a thread_id to say which conversation it is.
        self.graph = builder.compile(checkpointer=checkpointer)

    # Conditional edge: decides where to go after the llm node.
    def exists_action(self, state: AgentState) -> bool:
        """Route to action if the model asked for at least one tool call."""
        return len(state["messages"][-1].tool_calls) > 0

    # The llm node: sends the conversation to the model and stores its reply
    # (which holds either tool calls or the final answer). Thanks to the
    # checkpointer, state["messages"] includes earlier turns of the thread.
    def call_model(self, state: AgentState) -> dict:
        messages = state["messages"]
        # The system prompt is added on every call instead of being kept in the
        # state, so it isn't repeated in the conversation history.
        if self.system:
            messages = [SystemMessage(self.system), *messages]
        return {"messages": [self.model.invoke(messages)]}

    # The action node: runs every tool call from the model's last message.
    # The model can ask for several searches at once, so this loops over them.
    def take_action(self, state: AgentState) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            print(f"Calling: {call['name']} {call['args']}")
            # Even with tool calling the model can invent a tool name. Instead
            # of failing, tell it so and let it try again.
            if call["name"] not in self.tools:
                print(" ....bad tool name....")
                result = "bad tool name, retry"
            else:
                result = self.tools[call["name"]].invoke(call["args"])
            # The ToolMessage carries the call's id, so the model can match
            # each result to the call it made.
            results.append(
                ToolMessage(
                    tool_call_id=call["id"], name=call["name"], content=str(result)
                )
            )
        print("Back to the model!")
        return {"messages": results}


# The thread_id goes in the config of every call. It picks which saved
# conversation to load and where to save the new state.
def thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# Send one question on a thread and print each step as it finishes.
# stream() yields one event per node run: {node_name: what the node returned}.
def ask(agent: Agent, question: str, thread_id: str) -> None:
    print(f"\n--- thread {thread_id}: {question}")
    for event in agent.graph.stream(
        {"messages": [HumanMessage(question)]}, thread(thread_id)
    ):
        for node, update in event.items():
            for message in update["messages"]:
                # Print the model's text; tool calls and results are already
                # printed by take_action.
                if node == "llm" and message.content:
                    print(f"[{node}] {message.content}")


# Part 1: show that a thread remembers earlier questions.
def conversation_demo(model: BaseChatModel, tools: list[BaseTool], db: str) -> None:
    # from_conn_string is a context manager: it opens the SQLite connection
    # and closes it at the end of the with block.
    with SqliteSaver.from_conn_string(db) as memory:
        agent = Agent(model, tools, checkpointer=memory, system=PROMPT)

        # "What about in la?" and "Which one is warmer?" only make sense
        # because thread 1 remembers the earlier questions.
        ask(agent, "What is the weather in sf?", "1")
        ask(agent, "What about in la?", "1")
        ask(agent, "Which one is warmer?", "1")

        # Thread 2 has no history, so the model doesn't know which cities
        # are meant and should ask or guess.
        ask(agent, "Which one is warmer?", "2")

        # The saved state can be read back at any time.
        saved = agent.graph.get_state(thread("1"))
        print(f"\nThread 1 has {len(saved.values['messages'])} saved messages.")


# Part 2: print the answer token by token while it's being generated.
async def stream_tokens(model: BaseChatModel, tools: list[BaseTool], db: str) -> None:
    # astream_events is async, so it needs the async checkpointer.
    async with AsyncSqliteSaver.from_conn_string(db) as memory:
        agent = Agent(model, tools, checkpointer=memory, system=PROMPT)

        print("\n--- thread 4 (streaming tokens): What is the weather in SF?")
        # astream_events reports everything that happens inside the graph.
        # on_chat_model_stream events carry the model's output one chunk at a
        # time.
        async for event in agent.graph.astream_events(
            {"messages": [HumanMessage("What is the weather in SF?")]},
            thread("4"),
            version="v2",
        ):
            if event["event"] == "on_chat_model_stream":
                content = event["data"]["chunk"].content
                # Empty content means the model is building a tool call, so
                # only print text tokens. "|" shows where each chunk ends.
                if content:
                    print(content, end="|", flush=True)
        print()


if __name__ == "__main__":
    # Command line: an optional --model and where to store the checkpoints.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI chat model (default: {DEFAULT_MODEL}, from OPENAI_MODEL)",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="SQLite file for the checkpoints (default: in memory, lost on exit)",
    )
    args = parser.parse_args()

    # Build the model and the tool once; both demos use them.
    model = ChatOpenAI(model=args.model)
    tools = [TavilySearch(max_results=2)]
    print(f"Model: {args.model}, checkpoints: {args.db}")

    conversation_demo(model, tools, args.db)
    asyncio.run(stream_tokens(model, tools, args.db))
