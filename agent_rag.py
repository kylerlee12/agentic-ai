"""
Dual-LLM RAG agent: Executor (Student) + Reviewer (Judge).

- Executor: interprets questions, uses RAG (notes + Wikipedia), produces answers with reasoning.
- Reviewer: critiques the Executor's answer (consistency, correctness, hallucinations), gives
  structured feedback. Optional refinement round lets Executor revise using that feedback.
- Multi-turn: conversation loop with memory of recent turns (type 'exit' or 'quit' to end).
"""
import re
import random
import sys
import urllib.request
import warnings
from pathlib import Path
import os
import json
from datetime import datetime

# Show output immediately (no buffering) so ./run.sh doesn't look stuck
print("Starting dual-LLM RAG agent...", flush=True)
sys.stdout.flush()
sys.stderr.flush()

from langchain_core._api import LangChainDeprecationWarning

# Suppress Ollama/OllamaEmbeddings deprecation warnings (langchain-ollama has compat issues)
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

# ----------------------------
# 0. Check Ollama is running
# ----------------------------
print("Checking Ollama...", flush=True)
try:
    urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
except Exception:
    print("Warning: Ollama may not be running. Start it with 'ollama serve' or the Ollama app.", flush=True)
    print("The first LLM response can take 30-60 seconds while the model loads.\n", flush=True)

# ----------------------------
# 1. Load LLMs (Executor = Student, Reviewer = Judge)
# ----------------------------
print("Loading Executor & Reviewer LLMs...", flush=True)
# Executor: smaller, faster default model (change if you pull a larger one)
EXECUTOR_MODEL = "qwen2.5:0.5b"
# Reviewer (Judge): stronger model by default, override with REVIEWER_MODEL env if desired
REVIEWER_MODEL = os.environ.get("REVIEWER_MODEL", "qwen3:4b")

with warnings.catch_warnings():
    warnings.simplefilter("ignore", LangChainDeprecationWarning)
    executor_llm = Ollama(
        model=EXECUTOR_MODEL,
        temperature=0,
        timeout=600,
        num_predict=1024,  # lower = faster replies (was 2048)
    )
    reviewer_llm = Ollama(
        model=REVIEWER_MODEL,
        temperature=0,
        timeout=600,
        num_predict=1024,
    )

# ----------------------------
# 2. Load RAG notes + Wikipedia
# ----------------------------
print("Loading RAG documents...", flush=True)
documents = []
# Notes (always)
notes_path = "rag/notes.txt"
if Path(notes_path).exists():
    documents.extend(TextLoader(notes_path).load())
# Wikipedia (if downloaded)
wiki_dir = "rag/wikipedia"
if Path(wiki_dir).exists():
    wiki_loader = DirectoryLoader(wiki_dir, glob="*.txt", loader_cls=TextLoader)
    documents.extend(wiki_loader.load())

if not documents:
    raise FileNotFoundError("No RAG documents found. Add rag/notes.txt or run scripts/download_wikipedia.py")

# Use 384 chars (~100 tokens) to stay under nomic-embed-text context limit
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=384,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)
docs = text_splitter.split_documents(documents)

FAISS_INDEX_DIR = "rag/faiss_index"
with warnings.catch_warnings():
    warnings.simplefilter("ignore", LangChainDeprecationWarning)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

if Path(FAISS_INDEX_DIR).exists():
    print("Loading saved search index...", flush=True)
    vectorstore = FAISS.load_local(
        FAISS_INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("Ready.\n", flush=True)
else:
    print("Building search index (embedding chunks; may take 1-3 min)...", flush=True)
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(FAISS_INDEX_DIR)
    print("Ready. Index saved for next run.\n", flush=True)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ----------------------------
# 3. Create RAG chain
# ----------------------------

PROMPT = PromptTemplate(
    template="""Answer the question using the context below if relevant. Otherwise use your knowledge. Consider the conversation history if provided. Give a detailed answer.

{chat_history}

Context (from RAG):
{context}

Current question: {question}

Your answer:""",
    input_variables=["context", "question", "chat_history"],
)

# Reviewer (Judge) prompt: critique Executor's answer
REVIEWER_PROMPT = PromptTemplate(
    template="""You are the Reviewer. Your role is to evaluate the Executor's answer. Do NOT solve the problem yourself.

Original question:
{question}

Executor's answer:
{executor_answer}

Provide a structured critique:
1. LOGICAL CONSISTENCY: Is the reasoning coherent and free of contradictions?
2. CORRECTNESS: Are any claims or facts wrong or unsupported?
3. HALLUCINATIONS / WEAK ASSUMPTIONS: Note any made-up facts or shaky assumptions.
4. IMPROVEMENT: Specific, actionable feedback the Executor could use to revise the answer.

Keep your critique concise and constructive.""",
    input_variables=["question", "executor_answer"],
)

# ----------------------------
# 4. Memory + helpers and multi-turn loop
# ----------------------------

# Keep last N exchanges so context doesn't overflow (each exchange = user + assistant)
MAX_HISTORY_TURNS = 5
# Number of Student↔Judge refinement rounds per turn (>=1)
REVIEW_ROUNDS = int(os.environ.get("REVIEW_ROUNDS", "2"))
if REVIEW_ROUNDS < 1:
    REVIEW_ROUNDS = 1

# Simple long-term memory: JSON files under memory/ with per-session histories
MEMORY_DIR = Path("memory")
MEMORY_DIR.mkdir(exist_ok=True)

SESSION_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
SESSION_FILE = MEMORY_DIR / f"session_{SESSION_ID}.json"
GLOBAL_LOG_FILE = MEMORY_DIR / "all_sessions.jsonl"

# In-memory semantic index over past turns (built lazily)
memory_vectorstore = None


def format_chat_history(history: list[dict]) -> str:
    """Format conversation history for the Executor prompt."""
    if not history:
        return "Conversation history: (none)\n\n"
    lines = []
    for turn in history:
        lines.append(f"User: {turn['user']}")
        lines.append(f"Assistant: {turn['assistant']}")
    return "Conversation history:\n" + "\n".join(lines) + "\n\n"

def get_executor_response(question: str, conversation_history: list[dict]) -> str:
    """RAG + Executor with conversation memory."""
    docs = retriever.invoke(question) if hasattr(retriever, "invoke") else retriever.get_relevant_documents(question)
    context = "\n".join(d.page_content for d in docs) if docs else "(no relevant context)"
    chat_history = format_chat_history(conversation_history[-MAX_HISTORY_TURNS:])
    memory_context = load_memory_snippets(question)
    if memory_context:
        context = memory_context + "\n" + context
    prompt = PROMPT.format(context=context, question=question, chat_history=chat_history)
    return executor_llm.invoke(prompt).strip()


def load_memory_snippets(question: str, max_snippets: int = 10) -> str:
    """Search past session files for turns related to the question using semantic similarity.
    Retrieves extra candidates then re-ranks by recency (newer sessions preferred).
    """
    global memory_vectorstore
    if not MEMORY_DIR.exists():
        return ""
    q = question.strip()
    if not q:
        return ""

    # Lazily build an in-memory FAISS index over all past turns
    if memory_vectorstore is None:
        texts: list[str] = []
        metadatas: list[dict] = []
        # Newest sessions first so recency bias is implicit in ordering
        for path in sorted(MEMORY_DIR.glob("session_*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            for idx, turn in enumerate(data, start=1):
                user_raw = str(turn.get("user", ""))
                assistant_raw = str(turn.get("assistant", ""))
                text = f"User: {user_raw}\nAssistant: {assistant_raw}"
                texts.append(text)
                metadatas.append(
                    {
                        "session_file": path.name,
                        "turn": idx,
                    }
                )
        if not texts:
            return ""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LangChainDeprecationWarning)
            # Reuse the same embeddings object we use for documents
            memory_vectorstore = FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)

    if memory_vectorstore is None:
        return ""

    # Retrieve more candidates, then re-rank by recency (prefer newer sessions)
    retrieve_k = min(20, max_snippets * 3)
    try:
        docs = memory_vectorstore.similarity_search(q, k=retrieve_k)
    except Exception:
        return ""

    if not docs:
        return ""

    # Re-rank: prefer more recent sessions (session_YYYYMMDD_HHMMSS — later = newer)
    docs_sorted = sorted(docs, key=lambda d: (d.metadata or {}).get("session_file", ""), reverse=True)
    docs = docs_sorted[:max_snippets]

    snippets: list[str] = []
    for doc in docs:
        meta = doc.metadata or {}
        session_name = meta.get("session_file", "unknown_session")
        snippets.append(f"From past chat ({session_name}):\n{doc.page_content}")

    return "Relevant memory from previous chats:\n" + "\n\n".join(snippets) + "\n\n"


def is_question(text: str) -> bool:
    """Heuristic: treat input as a question only if it looks like one."""
    t = text.strip().lower()
    if not t:
        return False
    if "?" in t:
        return True
    starters = (
        "what",
        "why",
        "how",
        "who",
        "where",
        "when",
        "which",
        "can",
        "could",
        "should",
        "would",
        "do",
        "did",
        "is",
        "are",
    )
    return any(t.startswith(s + " ") or t == s for s in starters)


def handle_simple_math(question: str) -> str | None:
    """Detect simple arithmetic like 'what is 5000 multiplied by 5' and compute it."""
    q = question.lower()
    # Heuristic: must contain at least one digit and one math word/symbol
    if not re.search(r"\d", q):
        return None
    if not any(w in q for w in ("+", "-", "*", "x", "times", "multiplied by", "divide", "divided by", "over")):
        # still allow plain "what is 2+2" etc.
        if "what is" not in q and "what's" not in q:
            return None

    # Extract the part after "what is"/"what's" if present
    m = re.search(r"(?:what is|what's)\s+(.+)", q)
    expr = m.group(1) if m else q

    # Normalize common English math words to symbols
    replacements = [
        ("multiplied by", "*"),
        ("times", "*"),
        ("x", "*"),
        ("plus", "+"),
        ("minus", "-"),
        ("divided by", "/"),
        ("divide by", "/"),
        ("divide", "/"),
        ("over", "/"),
    ]
    for word, sym in replacements:
        expr = re.sub(r"\b" + re.escape(word) + r"\b", sym, expr)

    # Strip non-expression tail like "?" or words after the numbers
    expr = expr.split("?")[0]

    # Keep only safe characters
    expr_clean = re.sub(r"[^0-9\+\-\*/\.\(\)\s]", " ", expr)
    expr_clean = expr_clean.strip()

    # Must contain at least one operator
    if not re.search(r"[+\-*/]", expr_clean):
        return None

    # Safety: reject if any letters remain
    if re.search(r"[a-zA-Z]", expr_clean):
        return None

    try:
        result = eval(expr_clean, {"__builtins__": None}, {})
    except Exception:
        return None

    return f"The result is {result}."

def handle_random_integers(question: str) -> str | None:
    """Detect 'generate N random integers between A and B' and return result, or None."""
    q = question.lower()
    if not any(w in q for w in ("random", "generate", "pick", "choose")):
        return None
    # Find range: "1-100", "1 and 100", "1 to 100"
    range_m = re.search(r"(\d+)\s*(?:-|and|to)\s*(\d+)", q)
    if not range_m:
        return None
    lo, hi = int(range_m.group(1)), int(range_m.group(2))
    # Find count: "10 random", "generate 5", "5 numbers"
    count_m = re.search(r"(?:generate|give|pick|choose|create)\s+(?:me\s+)?(\d+)|(\d+)\s+(?:random|numbers|integers)", q)
    n = int(count_m.group(1) or count_m.group(2)) if count_m else 10
    n = min(max(1, n), 100)
    nums = [random.randint(lo, hi) for _ in range(n)]
    return f"Here are {n} random integers between {lo} and {hi}: {nums}"

conversation_history: list[dict] = []

print("Multi-turn chat. Type your question, or 'exit' / 'quit' to end.\n")

while True:
    question = input("You: ").strip()
    if not question or question.lower() in ("exit", "quit", "q"):
        print("Goodbye.")
        break

    print("Thinking...", flush=True)

    # Handle simple arithmetic and random number generation directly (no LLM needed)
    output = handle_simple_math(question)
    if output is None:
        direct_result = handle_random_integers(question)
        if direct_result:
            output = direct_result
        else:
            # Only run full RAG + memory pipeline if this looks like a real question.
            if is_question(question):
                output = get_executor_response(question, conversation_history)
                if not output:
                    output = "(Model returned no response. Try rephrasing or check Ollama.)"
            else:
                # Short, lightweight chat response without RAG lookup.
                chat_prompt = f"""You are a friendly conversational assistant.

Conversation so far:
{format_chat_history(conversation_history[-MAX_HISTORY_TURNS:])}

User: {question}

Respond briefly in 1–2 short sentences. Do NOT give long definitions, tutorials, or essays."""
                output = executor_llm.invoke(chat_prompt).strip()
                if not output:
                    output = "(No response generated.)"

    print("\n==============================")
    print("EXECUTOR (Student) OUTPUT")
    print("==============================")
    print(output)

    # Multiple Reviewer (Judge) critique + refinement rounds
    skip_refinement = os.environ.get("SKIP_REFINEMENT", "").strip().lower() in ("1", "true", "yes")
    for round_idx in range(1, REVIEW_ROUNDS + 1):
        print(f"\nReviewer (Judge) analyzing... [round {round_idx}/{REVIEW_ROUNDS}]", flush=True)
        reviewer_prompt = REVIEWER_PROMPT.format(
            question=question,
            executor_answer=output or "(No answer produced.)",
        )
        reviewer_critique = reviewer_llm.invoke(reviewer_prompt).strip()
        if not reviewer_critique:
            reviewer_critique = "(Reviewer returned no critique.)"

        print("\n==============================")
        print("REVIEWER (Judge) CRITIQUE")
        print("==============================")
        print(reviewer_critique)

        # If refinement is globally disabled, stop after the first critique
        if skip_refinement:
            break

        print("\nExecutor revising based on Reviewer feedback...", flush=True)
        refinement_prompt = f"""Original question: {question}

Your previous answer:
{output}

Reviewer's critique:
{reviewer_critique}

Revise your answer to address the critique. Keep what was correct; fix or clarify what was flagged. Give the revised answer only."""
        revised = executor_llm.invoke(refinement_prompt).strip()
        if revised:
            print("\n==============================")
            print("REVISED EXECUTOR OUTPUT")
            print("==============================")
            print(revised)
            output = revised
        else:
            print("(Executor returned no revision.)")
            break

    # Remember this turn for future context (store final revised answer)
    conversation_history.append({"user": question, "assistant": output})

    # Persist memory to disk (per-session file + global log)
    try:
        SESSION_FILE.write_text(
            json.dumps(conversation_history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    try:
        with GLOBAL_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "session": SESSION_ID,
                        "turn": len(conversation_history),
                        "user": question,
                        "assistant": output,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except Exception:
        pass

    # Invalidate memory index so next question rebuilds it and includes this turn
    global memory_vectorstore
    memory_vectorstore = None

    # Human feedback (optional; keeps loop going)
    print("\n==============================")
    print("REVIEW STEP (Human)")
    print("==============================")
    feedback = input(
        "Is the answer correct and well-reasoned? (yes / no / partially) or press Enter to continue: "
    ).strip().lower()
    if feedback == "yes":
        print("✅ Answer accepted.")
    elif feedback == "partially":
        improvement = input("What could be improved? ")
        print("\n⚠️ Partial approval. Improvement noted:", improvement)
    elif feedback == "no":
        correction = input("What is incorrect or missing? ")
        print("\n❌ Answer rejected. Feedback recorded:", correction)

    print()
