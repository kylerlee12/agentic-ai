from langchain_ollama import OllamaLLM
from langchain_classic.agents import Tool, initialize_agent, AgentType
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# -----------------------------
# 1. Load and split notes
# -----------------------------
with open("rag/notes.txt", "r") as f:
    notes = f.read()

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
chunks = splitter.create_documents([notes])

# -----------------------------
# 2. Create embeddings + vector DB
# -----------------------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

# -----------------------------
# 3. Retrieval tool
# -----------------------------
def retrieve_notes(query: str) -> str:
    results = vectorstore.similarity_search(query, k=2)
    return "\n".join([doc.page_content for doc in results])

retrieval_tool = Tool(
    name="RetrieveNotes",
    func=retrieve_notes,
    description="Retrieve relevant physics notes for a question"
)

# -----------------------------
# 4. Multiply tool (hand)
# -----------------------------
def multiply(input_str: str) -> str:
    a_str, b_str = input_str.split(",")
    a = int(a_str.strip())
    b = int(b_str.strip())
    return str(a * b)

multiply_tool = Tool(
    name="multiply",
    func=multiply,
    description="Multiply two integers. Input format: 'a,b'"
)

# -----------------------------
# 5. Initialize agent
# -----------------------------
llm = OllamaLLM(model="mistral")

tools = [multiply_tool, retrieval_tool]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# -----------------------------
# 6. Test agent
# -----------------------------
question = "What is the heat equation and multiply 6,7?"
result = agent.invoke(question)
print(result)

