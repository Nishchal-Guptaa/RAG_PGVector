import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from rag_pipeline import rag_answer
load_dotenv()

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

def gemini_chat(messages):
    response = model.invoke(messages)
    return response.content

answer = rag_answer("I want glow oversized hoodiee. I need atleast 3 options", gemini_chat)
print(answer)