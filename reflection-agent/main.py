"""Reflection agent: a writer node drafts a tweet, a critic node reviews it,
and the two loop until enough rounds have passed. The last message is the
final, improved tweet."""

from typing import TypedDict, Annotated

from dotenv import load_dotenv

# Load OPENAI_API_KEY (and optional LangSmith settings) from .env. This must run
# before importing chains, because chains creates the OpenAI client on import.
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


# The graph state: the data passed between nodes. It holds one key, the
# conversation so far. The add_messages reducer makes LangGraph append whatever
# a node returns to this list instead of replacing it, so nodes only return the
# new message and the history builds up automatically.
class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Node names, used when wiring edges and returned by the routing function.
REFLECT = "reflect"
GENERATE = "generate"


# Writer step: sends the whole conversation to the generation chain and adds
# its reply (a new or revised tweet, as an AI message) to the state.
def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


# Critic step: sends the whole conversation to the reflection chain. The
# critique is re-wrapped as a human message on purpose, so on the next turn the
# writer treats it as feedback from the user and revises its tweet, rather than
# seeing the model talking to itself.
def reflection_node(state: MessageGraph):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


# Build the graph on top of the state schema, register both nodes, and make
# the writer the first node to run.
builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


# Routing decision made after every writer step. Once the conversation has
# more than 6 messages (the original request plus 3 draft/critique rounds and
# the final draft), stop; otherwise send the latest draft to the critic.
# Change the number to get more or fewer rounds.
def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFLECT


# After the writer, follow whichever node should_continue returns. The path
# map lists the possible destinations so the graph drawing shows both branches.
builder.add_conditional_edges(GENERATE, should_continue, path_map=[REFLECT, END])
# After the critic, always go back to the writer. This closes the loop.
builder.add_edge(REFLECT, GENERATE)

# Validate the structure and turn it into a runnable graph, then print it as
# Mermaid text (paste into a Mermaid viewer) and as ASCII art (uses grandalf).
graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello LangGraph")
    # Initial state: a single user request asking to improve a draft tweet.
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    # Run the loop to completion. The result is the final state: the full list
    # of messages (request, drafts and critiques), with the best tweet last.
    response = graph.invoke(inputs)
    print(response)
