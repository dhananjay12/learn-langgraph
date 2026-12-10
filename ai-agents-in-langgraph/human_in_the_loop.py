"""The persistent research agent, extended with human-in-the-loop.

    llm --(tool calls?)--> [pause] action --> llm ...
    llm --(no tool calls)--> END

The graph is compiled with interrupt_before=["action"]: every time the model
asks for a tool call, the run stops before the tool runs. Because a
checkpointer saves the state, a human can then look at the pending tool call
and decide what happens next:

1. Interrupt and continue: stop before the tool, inspect, then go on.
2. Approval loop: ask "proceed?" before every tool call.
3. Edit the pending tool call before it runs (update_state).
4. Time travel: list the thread's saved states and replay from an old one.
5. Branch: go back to an old state, change the tool call, and run from there.
6. Add a message as if a node wrote it (as_node): give the model a fake tool
   result without running the tool.

Run: uv run human_in_the_loop.py
     uv run human_in_the_loop.py --model gpt-5.4
"""

import argparse
import os
from typing import Annotated, TypedDict
from uuid import uuid4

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
from langgraph.graph import END, START, StateGraph

PROMPT = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")


# NEW: a reducer that replaces a message when one with the same id comes in,
# and appends it otherwise. Editing a pending tool call (demos 3, 5) works by
# sending back the AI message with the same id but changed tool calls; with a
# plain "append" reducer like operator.add, it would be added twice instead of
# replaced. (LangGraph's add_messages does the same thing; it is written out
# here to show how it works.)
def reduce_messages(
    left: list[AnyMessage], right: list[AnyMessage]
) -> list[AnyMessage]:
    # Give every new message an id, so it can be replaced later.
    for message in right:
        if not message.id:
            message.id = str(uuid4())
    merged = left.copy()
    for message in right:
        for i, existing in enumerate(merged):
            # Same id: replace the existing message.
            if existing.id == message.id:
                merged[i] = message
                break
        else:
            # New id: append to the end.
            merged.append(message)
    return merged


# The state passed between the graph's nodes and saved by the checkpointer.
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], reduce_messages]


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
        # The checkpointer saves the state after every step (see
        # persistent_agent.py). NEW: interrupt_before stops the run before the
        # action node, so no tool runs until a human continues the thread.
        self.graph = builder.compile(
            checkpointer=checkpointer, interrupt_before=["action"]
        )

    # Conditional edge: decides where to go after the llm node.
    def exists_action(self, state: AgentState) -> bool:
        """Route to action if the model asked for at least one tool call."""
        return len(state["messages"][-1].tool_calls) > 0

    # The llm node: sends the conversation to the model and stores its reply
    # (which holds either tool calls or the final answer).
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# The thread_id goes in the config of every call. It picks which saved
# conversation to load and where to save the new state.
def thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# Run the graph and print each step until it ends or hits the interrupt.
# Pass messages to start a new turn, or None to continue a paused thread from
# its saved state. config is a thread, or a config pointing at one checkpoint.
def run(agent: Agent, messages: list[AnyMessage] | None, config: dict) -> None:
    inputs = {"messages": messages} if messages is not None else None
    for event in agent.graph.stream(inputs, config):
        for node, update in event.items():
            # An interrupt shows up as an "__interrupt__" event, not a node.
            if node == "__interrupt__":
                continue
            for message in update["messages"]:
                if message.content:
                    print(f"[{node}] {str(message.content)[:300]}")


# A short view of a thread's saved state: where it would go next, and the
# tool calls waiting to run (if any). The full StateSnapshot is very long.
def show_state(agent: Agent, config: dict) -> None:
    snapshot = agent.graph.get_state(config)
    print(f"next: {snapshot.next}")
    last = snapshot.values["messages"][-1]
    if getattr(last, "tool_calls", None):
        print(f"pending tool calls: {last.tool_calls}")


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


# 1. The run stops before the tool runs. stream(None, thread) continues it.
def interrupt_and_continue(agent: Agent) -> None:
    section("1. Run until the interrupt, inspect the state, then continue")
    config = thread("1")
    run(agent, [HumanMessage("Whats the weather in SF?")], config)
    # next == ("action",): the graph is paused just before the action node.
    show_state(agent, config)

    print("\n... continuing")
    run(agent, None, config)
    # next == (): the run has finished.
    show_state(agent, config)


# 2. Ask a human before every tool call. Anything but "y" stops the run; the
# thread stays paused and could still be continued later.
def approval_loop(agent: Agent) -> None:
    section("2. Ask for approval before every tool call")
    config = thread("2")
    run(agent, [HumanMessage("Whats the weather in LA?")], config)

    # While next isn't empty, the run is paused before a tool call.
    while agent.graph.get_state(config).next:
        show_state(agent, config)
        if input("proceed? (y/n) ").strip().lower() != "y":
            print("aborting")
            break
        run(agent, None, config)


# 3. Change the pending tool call before it runs. Returns the thread's config
# so demos 4-6 can use its history.
def edit_tool_call(agent: Agent) -> dict:
    section("3. Edit the pending tool call before it runs")
    config = thread("3")
    run(agent, [HumanMessage("Whats the weather in LA?")], config)

    snapshot = agent.graph.get_state(config)
    last = snapshot.values["messages"][-1]
    print(f"model asked for: {last.tool_calls}")

    # Keep the call's id and tool name, change only the query. The message
    # keeps its id too, so reduce_messages replaces it instead of adding it.
    call = last.tool_calls[0]
    last.tool_calls = [
        {
            "name": call["name"],
            "args": {"query": "current weather in Louisiana"},
            "id": call["id"],
        }
    ]
    agent.graph.update_state(config, snapshot.values)
    print("after update_state:")
    show_state(agent, config)

    print("\n... continuing with the edited tool call")
    run(agent, None, config)
    return config


# 4. Every step of a thread is saved. get_state_history lists the checkpoints,
# newest first, and any of them can be run again.
def time_travel(agent: Agent, config: dict):
    section("4. Time travel: list the saved states and replay an old one")
    states = list(agent.graph.get_state_history(config))
    for state in states:
        print(f"step {state.metadata['step']:>2}  next: {state.next}")

    # The oldest checkpoint paused before "action" holds the model's original
    # tool call, before it was edited in demo 3.
    to_replay = [s for s in states if s.next == ("action",)][-1]
    print(f"\nreplaying from step {to_replay.metadata['step']}:")
    print(f"pending tool calls: {to_replay.values['messages'][-1].tool_calls}")

    # Its config points at that exact checkpoint. Continuing from it runs the
    # original tool call again; the stop before "action" has already happened
    # there, so this runs to the end.
    run(agent, None, to_replay.config)
    return to_replay


# 5. Go back to the old checkpoint, change its tool call, and run from there.
# update_state on an old checkpoint creates a new branch; the original
# history is kept.
def branch(agent: Agent, to_replay) -> None:
    section("5. Go back in time, edit the tool call, and branch")
    last = to_replay.values["messages"][-1]
    call = last.tool_calls[0]
    last.tool_calls = [
        {
            "name": call["name"],
            "args": {"query": "current weather in LA, accuweather"},
            "id": call["id"],
        }
    ]
    # update_state returns the config of the new checkpoint (the branch).
    branch_config = agent.graph.update_state(to_replay.config, to_replay.values)
    show_state(agent, branch_config)
    run(agent, None, branch_config)


# 6. Add a message as if the action node had written it. The tool never runs:
# the model gets our made-up result and answers from it.
def mock_tool_result(agent: Agent, to_replay) -> None:
    section("6. Add a fake tool result as the action node (as_node)")
    call = to_replay.values["messages"][-1].tool_calls[0]
    state_update = {
        "messages": [
            ToolMessage(
                tool_call_id=call["id"],
                name=call["name"],
                content="54 degree celcius",
            )
        ]
    }
    # as_node="action" saves the update as if the action node had run, so the
    # graph moves on to the next node after action, which is llm.
    branch_config = agent.graph.update_state(
        to_replay.config, state_update, as_node="action"
    )
    show_state(agent, branch_config)
    run(agent, None, branch_config)


if __name__ == "__main__":
    # Command line: an optional --model.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI chat model (default: {DEFAULT_MODEL}, from OPENAI_MODEL)",
    )
    args = parser.parse_args()

    model = ChatOpenAI(model=args.model)
    tools = [TavilySearch(max_results=2)]
    print(f"Model: {args.model}")

    # from_conn_string is a context manager: it opens the SQLite connection
    # and closes it at the end of the with block. In memory, so the threads
    # are gone when the script ends.
    with SqliteSaver.from_conn_string(":memory:") as memory:
        agent = Agent(model, tools, checkpointer=memory, system=PROMPT)

        interrupt_and_continue(agent)
        approval_loop(agent)
        config = edit_tool_call(agent)
        to_replay = time_travel(agent, config)
        branch(agent, to_replay)
        mock_tool_result(agent, to_replay)
