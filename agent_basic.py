from langchain_ollama import OllamaLLM
from langchain_classic.agents import Tool, initialize_agent, AgentType

# --- Tool ---
def multiply(input_str: str) -> str:
    """
    Accepts a string like "12,7" and multiplies the numbers.
    Returns a string result.
    """
    try:
        a_str, b_str = input_str.split(",")
        a = int(a_str.strip())
        b = int(b_str.strip())
        return str(a * b)
    except Exception as e:
        return f"Error: {e}"

tools = [
    Tool(
        name="multiply",
        func=multiply,
        description="Multiply two integers. Input format: 'a,b' (e.g., '12,7')"
    )
]

# --- LLM ---
llm = OllamaLLM(model="mistral")

# --- Agent ---
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# --- Run ---
result = agent.invoke("What is 12,7 multiplied?")
print(result)

