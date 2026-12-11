"""An essay writer: plan, research, write, critique, and revise in a loop.

    planner --> research_plan --> generate --(more revisions?)--> reflect
                                     ^                               |
                                     |                               v
                                     +------------------- research_critique
    generate --(revision limit reached)--> END

Unlike the research agent, the model doesn't decide which step comes next.
The graph is a fixed pipeline of specialised steps, each with its own prompt,
that share one state (task, plan, research content, draft, critique):

1. planner: writes an outline for the essay.
2. research_plan: turns the task into search queries and collects results
   with Tavily.
3. generate: writes (or revises) the essay from the outline and research.
4. reflect: grades the draft like a teacher and writes a critique.
5. research_critique: searches for what the critique asks for, then goes back
   to generate for a revision.

The loop stops after max_revisions drafts.

Run: uv run essay_writer.py
     uv run essay_writer.py --task "Why is the sky blue?" --max-revisions 3
     uv run essay_writer.py --model gpt-5.4
"""

import argparse
import os
from typing import TypedDict

from dotenv import load_dotenv

# Load API keys from .env before creating the model and the Tavily client.
load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from tavily import TavilyClient

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
DEFAULT_TASK = "What is the difference between LangChain and LangSmith?"

PLAN_PROMPT = """You are an expert writer tasked with writing a high level outline of an essay. \
Write such an outline for the user provided topic. Give an outline of the essay along with any relevant notes \
or instructions for the sections."""

WRITER_PROMPT = """You are an essay assistant tasked with writing excellent 5-paragraph essays.\
Generate the best essay possible for the user's request and the initial outline. \
If the user provides critique, respond with a revised version of your previous attempts. \
Utilize all the information below as needed:

------

{content}"""

REFLECTION_PROMPT = """You are a teacher grading an essay submission. \
Generate critique and recommendations for the user's submission. \
Provide detailed recommendations, including requests for length, depth, style, etc."""

RESEARCH_PLAN_PROMPT = """You are a researcher charged with providing information that can \
be used when writing the following essay. Generate a list of search queries that will gather \
any relevant information. Only generate 3 queries max."""

RESEARCH_CRITIQUE_PROMPT = """You are a researcher charged with providing information that can \
be used when making any requested revisions (as outlined below). \
Generate a list of search queries that will gather any relevant information. Only generate 3 queries max."""


# The state shared by all steps. There is no reducer, so each node's return
# value overwrites those keys. (content is a list, but the research nodes
# return the whole list with the new results added.)
class AgentState(TypedDict):
    task: str  # the essay topic from the user
    plan: str  # outline from planner
    draft: str  # latest essay from generate
    critique: str  # latest critique from reflect
    content: list[str]  # research results, collected over all rounds
    revision_number: int  # number of the next draft (starts at 1)
    max_revisions: int  # stop after this many drafts


# with_structured_output makes the model answer with this shape instead of
# free text, so the search queries come back as a clean Python list.
class Queries(BaseModel):
    queries: list[str]


# A plain Tavily client (not a LangChain tool): here our code runs the
# searches, the model only writes the queries.
tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))


# Wraps the graph so the same essay writer can be built with any model and
# checkpointer.
class EssayWriter:

    def __init__(self, model, checkpointer=None):
        self.model = model

        builder = StateGraph(AgentState)
        builder.add_node("planner", self.plan_node)
        builder.add_node("research_plan", self.research_plan_node)
        builder.add_node("generate", self.generation_node)
        builder.add_node("reflect", self.reflection_node)
        builder.add_node("research_critique", self.research_critique_node)

        # Fixed order for the first draft: outline, research, write.
        builder.add_edge(START, "planner")
        builder.add_edge("planner", "research_plan")
        builder.add_edge("research_plan", "generate")
        # After each draft: stop, or critique it and revise.
        builder.add_conditional_edges(
            "generate", self.should_continue, {END: END, "reflect": "reflect"}
        )
        # Revision loop: critique, research what the critique asks for, rewrite.
        builder.add_edge("reflect", "research_critique")
        builder.add_edge("research_critique", "generate")
        # The checkpointer saves the state after every step, so a run can be
        # inspected (or continued) later by its thread_id.
        self.graph = builder.compile(checkpointer=checkpointer)

    # Search Tavily for each query and add the results' text to the content
    # collected so far. Shared by both research nodes.
    def search(self, queries: Queries, content: list[str]) -> list[str]:
        # Copy, so the list in the saved state isn't changed in place.
        content = list(content)
        for query in queries.queries:
            print(f"  searching: {query}")
            response = tavily.search(query=query, max_results=2)
            for result in response["results"]:
                content.append(result["content"])
        return content

    # 1. Write an outline for the essay.
    def plan_node(self, state: AgentState) -> dict:
        response = self.model.invoke(
            [SystemMessage(PLAN_PROMPT), HumanMessage(state["task"])]
        )
        return {"plan": response.content}

    # 2. Research the task before the first draft.
    def research_plan_node(self, state: AgentState) -> dict:
        queries = self.model.with_structured_output(Queries).invoke(
            [SystemMessage(RESEARCH_PLAN_PROMPT), HumanMessage(state["task"])]
        )
        # content isn't in the input, so it may not exist yet.
        return {"content": self.search(queries, state.get("content", []))}

    # 3. Write the essay, or a revision when there is a critique.
    def generation_node(self, state: AgentState) -> dict:
        # All research collected so far goes into the system prompt.
        content = "\n\n".join(state.get("content", []))
        request = f"{state['task']}\n\nHere is my plan:\n\n{state['plan']}"
        # On revisions, show the model its last draft and the critique, so it
        # can actually revise it (the prompt asks for that).
        if state.get("critique"):
            request += (
                f"\n\nHere is your previous draft:\n\n{state['draft']}"
                f"\n\nHere is the critique:\n\n{state['critique']}"
            )
        response = self.model.invoke(
            [
                SystemMessage(WRITER_PROMPT.format(content=content)),
                HumanMessage(request),
            ]
        )
        return {
            "draft": response.content,
            "revision_number": state.get("revision_number", 1) + 1,
        }

    # 4. Grade the draft like a teacher.
    def reflection_node(self, state: AgentState) -> dict:
        response = self.model.invoke(
            [SystemMessage(REFLECTION_PROMPT), HumanMessage(state["draft"])]
        )
        return {"critique": response.content}

    # 5. Research what the critique asks for, before the next revision.
    def research_critique_node(self, state: AgentState) -> dict:
        queries = self.model.with_structured_output(Queries).invoke(
            [SystemMessage(RESEARCH_CRITIQUE_PROMPT), HumanMessage(state["critique"])]
        )
        return {"content": self.search(queries, state.get("content", []))}

    # Conditional edge after generate: revision_number is already the number
    # of the next draft, so stop once it would go past max_revisions.
    def should_continue(self, state: AgentState) -> str:
        if state["revision_number"] > state["max_revisions"]:
            return END
        return "reflect"


if __name__ == "__main__":
    # Command line: the essay topic, how many drafts, and the model.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default=DEFAULT_TASK, help="essay topic")
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=2,
        help="number of drafts to write (default: 2)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI chat model (default: {DEFAULT_MODEL}, from OPENAI_MODEL)",
    )
    args = parser.parse_args()

    model = ChatOpenAI(model=args.model)
    print(f"Model: {args.model}")

    # from_conn_string is a context manager: it opens the SQLite connection
    # and closes it at the end of the with block.
    with SqliteSaver.from_conn_string(":memory:") as memory:
        writer = EssayWriter(model, checkpointer=memory)
        print(writer.graph.get_graph().draw_mermaid())

        thread = {"configurable": {"thread_id": "1"}}
        initial_state = {
            "task": args.task,
            "max_revisions": args.max_revisions,
            "revision_number": 1,
        }
        # stream() yields one event per step: {node_name: what it returned}.
        # Print which step ran and the start of what it wrote.
        for event in writer.graph.stream(initial_state, thread):
            for node, update in event.items():
                print(f"\n--- {node}")
                for key, value in update.items():
                    if key == "content":
                        print(f"content: {len(value)} research results")
                    else:
                        print(f"{key}: {str(value)[:500]}")

        # The final essay is the last draft in the saved state.
        final = writer.graph.get_state(thread).values
        print(f"\n{'=' * 70}\nFINAL ESSAY\n{'=' * 70}\n{final['draft']}")
