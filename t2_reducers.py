from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END


class ShoppingState(TypedDict):
    items: Annotated[list[str], operator.add]
    total_price: Annotated[float, operator.add]


def add_apple(state: ShoppingState):
    return {
        "items": ["apple"],
        "total_price": 2.0,
    }


def add_banana(state: ShoppingState):
    return {
        "items": ["banana"],
        "total_price": 1.5,
    }


graph = StateGraph(ShoppingState)

graph.add_node("apple", add_apple)
graph.add_node("banana", add_banana)

graph.add_edge(START, "apple")
graph.add_edge(START, "banana")

graph.add_edge("apple", END)
graph.add_edge("banana", END)

app = graph.compile()

result = app.invoke(
    {
        "items": [],
        "total_price": 0.0,
    }
)

print(result)