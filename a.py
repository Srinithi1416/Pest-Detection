import streamlit as st
import google.generativeai as genai

API_KEY = "AIzaSyCxmgobAOiDg42R20OMWsf31Mf-4zhBQFs"
genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-pro")
chat = model.start_chat(history=[])

st.title("💬 Gemini Chatbot")

prompt = st.text_input("You:", "")

if prompt:
    response = chat.send_message(prompt)
    st.markdown(f"**Gemini**: {response.text}")