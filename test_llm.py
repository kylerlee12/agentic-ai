from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="mistral")

response = llm.invoke(
    "Explain what a finite element mesh is in simple terms."
)

print(response)

