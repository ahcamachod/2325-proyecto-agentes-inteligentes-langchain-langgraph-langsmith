import os
from dotenv import load_dotenv
from rich import print
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from indexar import embeddings
from langchain_core.runnables import RunnablePassthrough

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

# Sin chain
# def llamar_llm(texto):
#     resultado = llm.invoke(prompt.invoke({"question": texto}))
#     return resultado

# con chain
def llamar_llm(texto):
    chain = {"context": retriever | formatear_chunks, "question": RunnablePassthrough()} | prompt | llm
    resultado = chain.invoke(texto)
    return resultado

if __name__ == "__main__":
    print(llamar_llm("Hola, ¿cuáles productos están disponibles?"))