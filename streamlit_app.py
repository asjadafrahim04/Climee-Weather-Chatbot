import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AnyMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
import os
load_dotenv()

# TOOL — FULL DOCSTRING + COUNTRY CODE FIX
from langchain.tools import tool
import requests

@tool
def get_current_weather(location: str) -> str:
    """Get real-time weather for any city."""
    location = location.split(",")[0].strip()
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={location}&appid={api_key}&units=metric"
    try:
        data = requests.get(url).json()
        if data.get("cod") != 200:
            return f"City not found: {location}"
        city = data["name"]
        country = data["sys"]["country"]
        temp = round(data["main"]["temp"])
        feels = round(data["main"]["feels_like"])
        desc = data["weather"][0]["description"].title()
        humidity = data["main"]["humidity"]
        wind = round(data["wind"]["speed"])
        return f"{city}, {country}\nTemperature: {temp}°C\nCondition: {desc}\nHumidity: {humidity}%\nWind: {wind} m/s\nFeels like: {feels}°C"
    except:
        return "Weather service error."

# FULL LANGGRAPH WORKFLOW — FIXED RECURSION!
class State(TypedDict):
    messages: Annotated[list[AnyMessage], "append"]

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
llm_with_tools = llm.bind_tools([get_current_weather])

def call_model(state: State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# CORRECT WORKFLOW — STOPS AFTER TOOL!
workflow = StateGraph(State)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools=[get_current_weather]))

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
workflow.add_edge("tools", END)  # ← THIS STOPS THE LOOP!

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# UI
st.set_page_config(page_title="Climee - Real Time Weather Chatbot", page_icon="☁️")
st.title("☁️ Climee - Real Time Weather Chatbot")
st.caption("Advanced LangGraph + Groq")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"].replace("\n", "\n\n"))

if prompt := st.chat_input("Enter city name"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Fetching weather..."):
            config = {"configurable": {"thread_id": "climee_session"}}
            result = app.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config=config
            )
            reply = result["messages"][-1].content
            st.markdown(reply.replace("\n", "\n\n"))
            st.session_state.messages.append({"role": "assistant", "content": reply})
