# TypedDict -> Used to define the structure of the graph state
# Annotated -> Used to attach reducers (like add_messages) to state fields
from typing import TypedDict, Annotated

# Core LangGraph imports
# StateGraph -> Creates a graph workflow
# START/END -> Special nodes representing graph entry and exit points
from langgraph.graph import StateGraph, START, END

# Reducer specifically designed for chat message histories
# Instead of replacing messages, it appends/merges them
from langgraph.graph.message import add_messages

# Loads environment variables from .env file
from dotenv import load_dotenv

# Message types used by LangChain chat models
from langchain_core.messages import (
    BaseMessage,      # Parent type for all messages
    HumanMessage,     # Message sent by user
    AIMessage,        # Message returned by AI
    SystemMessage,    # Instructions given to the model
)

# Gemini integration
from langchain_google_genai import ChatGoogleGenerativeAI


# Load GOOGLE_API_KEY from .env
load_dotenv()


# Create Gemini model instance
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
)


# -----------------------------
# GRAPH STATE DEFINITION
# -----------------------------
# Every LangGraph workflow maintains a state object.
# Nodes read from state and return updates to state.
class ChatState(TypedDict):

    # messages is a list of chat messages
    #
    # add_messages is a reducer.
    #
    # Without reducer:
    #     new value overwrites old value
    #
    # With add_messages:
    #     new messages are appended to existing messages
    #
    # Example:
    # Existing:
    #   [HumanMessage("Hi")]
    #
    # Node returns:
    #   [AIMessage("Hello")]
    #
    # Result:
    #   [HumanMessage("Hi"), AIMessage("Hello")]
    messages: Annotated[list[BaseMessage], add_messages]


# -----------------------------
# NODE FUNCTION
# -----------------------------
# A node receives the current graph state.
# It performs some work and returns state updates.
def chat(state: ChatState):

    # Send messages to Gemini
    response = model.invoke(

        [
            # System message acts like permanent instructions
            SystemMessage(
                content=(
                    "You are an expert in technical questions. "
                    "If the user asks a non-technical question, politely refuse."
                )
            ),

            # Insert all previous conversation messages
            #
            # Example:
            # Human: Hi
            # AI: Hello
            # Human: What is Python?
            #
            # These are all passed to the model.
            *state["messages"],
        ]
    )

    # Return state update
    #
    # IMPORTANT:
    # We return an AIMessage object,
    # not response.content.
    #
    # add_messages reducer will append it
    # to existing history.
    return {
        "messages": [response]
    }


# -----------------------------
# BUILD GRAPH
# -----------------------------

# Create graph using ChatState schema
graph = StateGraph(ChatState)

# Register node
#
# "chat" = node name
# chat = function to execute
graph.add_node("chat", chat)

# Graph flow:
#
# START --> chat --> END
#
# Each invocation:
# 1. enters START
# 2. executes chat node
# 3. exits END
graph.add_edge(START, "chat")
graph.add_edge("chat", END)

# Compile graph into executable app
app = graph.compile()


# -----------------------------
# TERMINAL CHAT LOOP
# -----------------------------

# Local state object
#
# NOTE:
# This does NOT automatically persist
# conversation history across invocations.
#
# For production use:
# use MemorySaver checkpointer.
state = {
    "messages": []
}


# Infinite loop until user exits
while True:

    # Read user input
    user_input = input("\nYou: ")

    # Exit conditions
    if user_input.lower() in ["exit", "quit", "bye"]:
        break

    # Invoke graph
    result = app.invoke(

        {
            # Add latest user message
            #
            # Example:
            # HumanMessage("What is Python?")
            "messages": [
                HumanMessage(content=user_input)
            ]
        },

        # IMPORTANT:
        # Second parameter is config,
        # NOT graph state.
        #
        # This code works but doesn't actually
        # preserve conversation history.
        #
        # For memory use:
        # MemorySaver + thread_id
        state,
    )

    # Print latest AI message
    #
    # result["messages"] contains:
    #
    # [
    #   HumanMessage(...),
    #   AIMessage(...)
    # ]
    #
    # Last message is the AI response.
    print("\nAI:", result["messages"][-1].content)