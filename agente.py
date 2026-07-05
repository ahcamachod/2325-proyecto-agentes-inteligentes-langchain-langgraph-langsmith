import os
from dotenv import load_dotenv
from rich import print
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from indexar import embeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated
from langchain_core.runnables.graph import MermaidDrawMethod
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model=os.getenv("GROQ_MODEL"),
    temperature=0)

prompt = ChatPromptTemplate.from_template(
    "Eres un asistente del Petshop Mundo Animalia. Responde de manera amigable y profesional.\n"
    "Contexto: {context}\n"
    "Pregunta: {question}\n"

)

vectorstore = FAISS.load_local("vectorstore",embeddings,allow_dangerous_deserialization=True)

retriever = vectorstore.as_retriever(search_kwargs={"k":4})

def formatear_chunks(chunks):
    return "\n\n".join(chunk.page_content for chunk in chunks)

@tool
def busca_rag(query: str) -> str:
    """
    Búsqueda de informaciones sobre el Petshop Animalia, como: descripción,
    dirección, productos, políticas, fidelidad y dudas frecuentes.
    """
    chunks = retriever.invoke(query)
    return formatear_chunks(chunks)

class Estado(TypedDict):
    messages: Annotated[list,add_messages]

def llamar_llm(estado: Estado) -> Estado:
    return {"messages":[llm.invoke(estado["messages"])]}

herramientas = [busca_rag]

llm_con_herramientas = llm.bind_tools(herramientas)

def llamar_llm_con_herramientas(estado: Estado) -> Estado:
    return {"messages":[llm.invoke(estado["messages"])]}

builder = StateGraph(Estado)
builder.add_edge(START,"LLM")
builder.add_node("LLM", llamar_llm_con_herramientas)
builder.add_conditional_edges("LLM",tools_condition)
builder.add_edge("tools","LLM")
builder.add_node("tools",ToolNode(herramientas))
builder.add_edge("LLM",END)

graph = builder.compile()

img_data = graph.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API)
with open("grafo.png","wb") as f:
    f.write(img_data)

def llamar_grafo(texto):
    return graph.invoke(Estado({"messages":[SystemMessage(content="Eres un asistente del Petshop Mundo Animalia. Responde de manera amigable y profesional."),
    HumanMessage(content=texto) 
    ]}))

# con chain
# def llamar_llm(texto):
#     chain = {"context": busca_rag, "question": RunnablePassthrough()} | prompt | llm
#     resultado = chain.invoke(texto)
#     return resultado

if __name__ == "__main__":
    # print(llamar_llm("Hola, ¿cuáles productos están disponibles?"))
    print(llamar_grafo("Hola, ¿cuáles productos están disponibles?"))