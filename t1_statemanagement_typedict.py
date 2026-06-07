from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import START, END, StateGraph

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
)


class WeatherState(TypedDict):
    location: str
    weather: str
    poem: str


def get_weather(state: WeatherState):
    location = state["location"]

    response = model.invoke(
        f"Describe the current weather in {location} in 2-3 sentences."
    )

    return {
        "weather": response.content
    }


def generate_poem(state: WeatherState):
    response = model.invoke(
        f"Write a short poem about this weather:\n\n{state['weather']}"
    )

    return {
        "poem": response.content
    }


graph = StateGraph(WeatherState)

graph.add_node("get_weather", get_weather)
graph.add_node("generate_poem", generate_poem)

graph.add_edge(START, "get_weather")
graph.add_edge("get_weather", "generate_poem")
graph.add_edge("generate_poem", END)

app = graph.compile()

result = app.invoke(
    {
        "location": "New York",
        "weather": "",
        "poem": "",
    }
)

print(result["poem"])