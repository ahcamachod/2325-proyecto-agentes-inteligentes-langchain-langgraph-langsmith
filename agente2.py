from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from agente import llm, herramientas, prompt_sistema
from langchain_core.messages import HumanMessage
from rich import print

memory = MemorySaver()

my_agent = create_agent(model=llm, tools=herramientas, system_prompt=prompt_sistema) # removemos el checkpointer

config = {"configurable":{"thread_id":"sesion_1"}}

if __name__ == "__main__":
    prompts = ["Mi nombre es Penelope", "Cómo funciona el programa de fidelidad?", "Cuántos puntos tengo?"]
    for prompt in prompts:
        print(my_agent.invoke({"messages":[HumanMessage(content=prompt)]},config=config)["messages"][-1].content)