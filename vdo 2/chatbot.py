
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0,
)

model = ChatHuggingFace(llm=llm)

# Chat history
chat_history = [
    SystemMessage(content="You are a helpful AI assistant") 
]

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    try:
        result = model.invoke(chat_history)

        chat_history.append(AIMessage(content=result.content))

        print("AI:", result.content)

    except Exception as e:
        print("Error:", e)
        chat_history.pop()
        break

print("\nFinal Chat History:")
print(chat_history)
