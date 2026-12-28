# AI Agent with Ollama, ChromaDB RAG & FastMCP

A local, privacy-first **AI Agent** built from scratch in Python using **Ollama** (OpenAI-compatible API), **ChromaDB** for Retrieval-Augmented Generation (RAG), and **FastMCP** (Model Context Protocol) for dynamic tool discovery — without relying on black-box agent frameworks like LangChain.

---

## High-Level Design (HLD)

### 1. System Architecture

```mermaid
flowchart LR
    U["User CLI"] <--> A["Agent Loop<br/>simp_ai.py"]
    A <--> LLM["Ollama LLM"]
    A <--> M["Chat Memory<br/>memory.py"]
    A <--> T["Tool Router<br/>tools.py"]
    T <--> MCP["FastMCP Server<br/>utility_server.py"]
    T <--> RAG["ChromaDB RAG<br/>rag.py"]
```

---

### 2. End-to-End Request Flow

```mermaid
sequenceDiagram
    actor User
    participant Agent as Agent (simp_ai.py)
    participant LLM as Ollama LLM
    participant Tools as MCP & ChromaDB

    User->>Agent: Ask question
    Agent->>LLM: Send history + tools
    LLM-->>Agent: Request tool call
    Agent->>Tools: Run MCP tool or RAG search
    Tools-->>Agent: Return result + citation
    Agent->>LLM: Send tool result
    LLM-->>User: Stream final answer
    Agent->>Agent: Save chat atomically
```

**Step-by-step lifecycle:**
1. **Startup:** `rag.py` loads (or indexes) 59 chunks in `chroma_db/`, `tools.py` discovers tools from `utility_server.py` via FastMCP `list_tools()`, and `memory.py` offers to resume your last chat.
2. **Agent Loop (`MAX_STEPS = 5`):** `simp_ai.py` streams responses from Ollama, reassembles split tool-call chunks, routes MCP tools (`get_current_time`, `get_user_city`, `get_city_weather`) to FastMCP and `search_knowledge_base` to ChromaDB, and loops until the model gives a final answer.
3. **Persistence:** `memory.py` saves the conversation atomically (`.tmp` → `os.replace`) into `chats/*.json`.

---

### 3. RAG Pipeline

```mermaid
flowchart LR
    KB["7 Policy Docs<br/>knowledge_base/"] --> C["Paragraph Chunker<br/>+ Metadata"]
    C --> DB[("ChromaDB<br/>chroma_db/")]
    Q["User Query"] --> DB
    DB --> R["Top-3 Cited Chunks"]
```

---

### 4. Component Breakdown & Design Decisions

| Module | Responsibility | Key Design Choice |
| :--- | :--- | :--- |
| **[simp_ai.py](simp_ai.py)** | Async CLI loop, token streaming, tool-call delta reassembly, slash commands | Uses a `MAX_STEPS = 5` `for ... else` guard to prevent infinite tool loops and keeps one warm MCP connection open for the whole session. |
| **[tools.py](tools.py)** | Dynamic MCP tool discovery, schema translation, hybrid local/MCP execution | Decouples tool definitions from the agent loop. Adding a new `@mcp.tool()` in `utility_server.py` requires **zero changes** in `tools.py` or `simp_ai.py`. |
| **[mcp_servers/utility_server.py](mcp_servers/utility_server.py)** | Standalone FastMCP tool server (`get_current_time`, `get_user_city`, `get_city_weather`) | Communicates over `stdio` using the standard Model Context Protocol, making the tools reusable by any MCP-compatible host. |
| **[rag.py](rag.py)** | Document loading, paragraph chunking, persistent ChromaDB indexing & cosine search | Uses `PersistentClient` on disk so vectors survive restarts, and stores `source` + `chunk_id` in metadata to support inline citations. |
| **[memory.py](memory.py)** | Save, list, and load chat histories as JSON files | Uses atomic writes (`.tmp` + `os.replace`) to prevent file corruption on crash, and validates JSON structure (`dict` + `messages` list) on load. |
| **[eval_rag.py](eval_rag.py)** | Automated offline retrieval benchmark | Evaluates `rag.search()` directly (without LLM latency) so retrieval regressions are caught in ~1 second. |

---

## Key Features

- **From-Scratch Agent Loop**: Streams tokens in real time, reassembles fragmented tool-call JSON deltas across chunks, chains multiple tool calls with a `MAX_STEPS` guard, and handles `Ctrl+C` interruption cleanly.
- **Dynamic MCP Tool Discovery**: Discovers tools at startup via FastMCP (`list_tools()`), translates MCP schemas to OpenAI tool format, and routes calls across MCP tools and local RAG seamlessly.
- **Persistent ChromaDB RAG**: Indexes company policy & engineering documents into `chroma_db/` with cosine similarity search and source citations (e.g., `(leave_policy.txt #2)`).
- **Crash-Proof Persistent Memory**: Atomic JSON persistence with startup resume prompt and `/new`, `/chats`, `/resume` commands.
- **Automated RAG Evaluation**: Benchmarks retrieval accuracy across all 7 knowledge base files using **Hit@1**, **Hit@3**, and **MRR**.

---

## RAG Evaluation Results

Tested via `python eval_rag.py` across 14 ground-truth queries spanning all 7 documents in `knowledge_base/`:

| Metric | Score |
| :--- | :--- |
| **Total Queries** | 14 |
| **Hit@1** | 14/14 (100.0%) |
| **Hit@3** | 14/14 (100.0%) |
| **MRR (Mean Reciprocal Rank)** | 1.000 |

---

## Project Structure

```text
ai-agent-ollama/
├── simp_ai.py                  # Main async CLI agent loop + streaming tool calls
├── tools.py                    # Hybrid tool router (FastMCP client + local RAG)
├── rag.py                      # Persistent ChromaDB indexing & cosine search
├── memory.py                   # Atomic JSON chat history storage & validation
├── eval_rag.py                 # Retrieval evaluation suite (Hit@1, Hit@3, MRR)
├── mcp_servers/
│   └── utility_server.py       # FastMCP server (time, user city, weather tools)
├── knowledge_base/             # Company HR, leave, medical, travel, tech & RCA docs
├── utilities/
│   └── utilities.py            # Debug logging helper
├── Testing/                    # Incremental learning & sandbox experiments
├── requirements.txt            # Python dependencies
└── .env.example                # Environment variable template
```

---

## Quickstart

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) running locally with a tool-capable model (e.g., `qwen2.5:7b` or `llama3.1`):
  ```bash
  ollama pull qwen2.5:7b
  ```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Copy `.env.example` to `.env` and set your model/URL:
```bash
cp .env.example .env
```

### 4. Run the Agent
```bash
python simp_ai.py
```

**CLI Commands:**
- `/new` — start a fresh conversation (keeps previous chat saved)
- `/chats` — list all saved conversations
- `/resume` — pick and continue a previous conversation
- `exit`, `quit`, or `bye` — exit the agent

### 5. Run RAG Evaluation
```bash
python eval_rag.py
```
