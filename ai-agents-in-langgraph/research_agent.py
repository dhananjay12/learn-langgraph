"""A research agent that uses the model's native tool calling and Tavily web search.

    llm --(tool calls?)--> action --> llm ...
    llm --(no tool calls)--> END

llm calls the model with the system prompt and the message history. The
model is bound to the tools, so instead of writing an "Action:" line it
returns structured tool calls (name, args, id). action runs each of them and
sends the results back as ToolMessages, matched to the call by its id.

Run: uv run research_agent.py "your question"
     uv run research_agent.py --model gpt-5.4 "your question"
"""

import argparse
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
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

PROMPT = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
DEFAULT_QUESTION = (
    "Who won the super bowl in 2024? In what state is the winning team headquarters "
    "located? What is the GDP of that state? Answer each question."
)


# The state passed between the graph's nodes. Each node returns new messages,
# and add_messages appends them to the list instead of replacing it, so the
# list holds the whole conversation.
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# Wraps the graph so the same agent can be built with any model, tools and
# system prompt.
class Agent:

    def __init__(self, model: BaseChatModel, tools: list[BaseTool], system: str = ""):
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
        self.graph = builder.compile()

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


if __name__ == "__main__":
    # Command line: an optional --model and the question.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI chat model (default: {DEFAULT_MODEL}, from OPENAI_MODEL)",
    )
    parser.add_argument("question", nargs="*", help="question to research")
    args = parser.parse_args()

    # Build the agent: the chosen OpenAI model with Tavily web search as its
    # only tool.
    model = ChatOpenAI(model=args.model)
    search = TavilySearch(max_results=4)
    agent = Agent(model, [search], system=PROMPT)

    question = " ".join(args.question) or DEFAULT_QUESTION
    print(f"Model: {args.model}")
    # Print the graph as a Mermaid diagram (paste it into mermaid.live to see it).
    print(agent.graph.get_graph().draw_mermaid())
    # Run the graph with the question as the first message. invoke returns the
    # final state, whose last message is the model's answer.
    result = agent.graph.invoke({"messages": [HumanMessage(question)]})
    print(result["messages"][-1].content)
