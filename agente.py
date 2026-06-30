import os
from dotenv import load_dotenv
from rich import print
from langchain_groq import ChatGroq


load_dotenv()

# print(os.getenv("TEST2","No existe"))

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model=os.getenv("GROQ_MODEL"))

print(llm.invoke("Hola, ¿cómo estás?"))