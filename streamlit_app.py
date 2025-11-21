import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import os
load_dotenv()

# Tool – FIXED WITH DOCSTRING
from langchain.tools import tool
import requests

@tool
def get_current_weather(location: str) -> str:
    """Get current weather information for the specified city.

    Args:
        location: Name of the city (e.g., London, Dhaka, Tokyo)

    Returns:
        Formatted string with city, temperature, condition, humidity, wind, and feels-like temperature.
    """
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

# Agent
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
agent = create_react_agent(llm, [get_current_weather])

# Clean & Beautiful UI
st.set_page_config(page_title="Climee - Weather Chatbot", page_icon="☁️")
st.title("☁️ Climee - Weather Chatbot")
st.caption("Enter any city name – get real weather instantly")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"].replace("\n", "\n\n"))

# User input
if prompt := st.chat_input("Enter city name (e.g. London, Dhaka, Tokyo)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Fetching weather..."):
            result = agent.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config={"recursion_limit": 10}
            )
            reply = "Weather service error."
            for msg in reversed(result["messages"]):
                if msg.type == "tool":
                    reply = msg.content
                    break
            st.markdown(reply.replace("\n", "\n\n"))
            st.session_state.messages.append({"role": "assistant", "content": reply})
