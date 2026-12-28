# AI Agent with Ollama, ChromaDB RAG & FastMCP

A local, privacy-first **AI Agent** built from scratch in Python using **Ollama** (OpenAI-compatible API), **ChromaDB** for Retrieval-Augmented Generation (RAG), and **FastMCP** (Model Context Protocol) for dynamic tool discovery — without relying on black-box agent frameworks like LangChain.

---

## High-Level Design (HLD)

### 1. System Architecture Diagram

```mermaid
flowchart TB
    subgraph CLI["CLI Layer - simp_ai.py"]
        U["User Terminal"]
        CMD["Slash Commands<br/>/new, /chats, /resume"]
        OUT["Streaming Output"]
    end

    subgraph CORE["Agent Core - simp_ai.py"]
        HIST["Conversation History<br/>messages list"]
        LOOP["Agent Loop<br/>MAX_STEPS = 5"]
        REASM["Tool-Call Reassembler"]
    end

    subgraph LLM_LAYER["Local LLM"]
        OLLAMA["Ollama Server<br/>OpenAI-Compatible API"]
    end

    subgraph TOOLS_LAYER["Hybrid Tool Router - tools.py"]
        DISC["Dynamic Tool Loader<br/>load_all_tools"]
        ROUTER{"run_tool Router"}
    end

    subgraph MCP_LAYER["FastMCP Server - stdio"]
        FASTMCP["utility_server.py"]
        MTOOLS["get_current_time<br/>get_user_city<br/>get_city_weather"]
        WTTR["wttr.in API"]
    end

    subgraph RAG_LAYER["Local RAG - rag.py"]
        SEARCH["search top_k=3"]
        CHROMA[("ChromaDB<br/>chroma_db/")]
        KB[("knowledge_base/*.txt")]
    end

    subgraph PERSIST["Memory & Evals"]
        MEM["memory.py<br/>Atomic JSON Save"]
        CHATS[("chats/*.json")]
        EVAL["eval_rag.py<br/>Hit@1, Hit@3, MRR"]
    end

    U --> CMD
    CMD -->|"Query"| HIST
    CMD -->|"/chats, /resume"| MEM
    HIST --> LOOP
    LOOP -->|"messages + tools"| OLLAMA
    OLLAMA -->|"Text Chunks"| OUT
    OLLAMA -->|"Tool Deltas"| REASM
    REASM -->|"Parsed Calls"| ROUTER

    DISC -->|"list_tools"| FASTMCP
    DISC -->|"All Schemas"| LOOP

    ROUTER -->|"MCP Call"| FASTMCP
    FASTMCP --> MTOOLS --> WTTR

    ROUTER -->|"Local RAG"| SEARCH
    SEARCH --> CHROMA
    KB -->|"Indexed Once"| CHROMA

    ROUTER -->|"Tool Result"| HIST
    LOOP -->|"Final Answer"| MEM --> CHATS
    EVAL -->|"14 Test Queries"| SEARCH
```

---

### 2. Complete End-to-End Request Flow (Sequence Diagram)

This diagram traces the exact lifecycle from app startup to a multi-step chained query (*"What is the weather in my city and what is our maternity leave policy?"*) and final disk persistence.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as simp_ai.py
    participant Tools as tools.py
    participant MCP as utility_server.py
    participant RAG as rag.py (ChromaDB)
    participant LLM as Ollama LLM
    participant Mem as memory.py

    Note over Agent,Mem: Phase 1 — Startup & Dynamic Tool Discovery
    Agent->>RAG: init_vector_store()
    RAG-->>Agent: Loaded 59 chunks from chroma_db/
    Agent->>MCP: Connect over stdio (FastMCP Client)
    Agent->>Tools: load_all_tools(mcp_client)
    Tools->>MCP: list_tools()
    MCP-->>Tools: get_current_time, get_user_city, get_city_weather
    Tools-->>Agent: 4 tools ready (3 MCP + 1 local RAG)
    Agent->>Mem: list_chats() -> offer to resume last chat

    Note over User,LLM: Phase 2 — Multi-Step Streaming Agent Loop (MAX_STEPS = 5)
    User->>Agent: "Weather in my city + maternity leave policy?"

    Note over Agent,MCP: Step 1 — Find user's city via MCP
    Agent->>LLM: stream_chat(messages, all_tools)
    LLM-->>Agent: tool_call -> get_user_city()
    Agent->>Tools: run_tool("get_user_city")
    Tools->>MCP: call_tool("get_user_city")
    MCP-->>Tools: "Bangalore"
    Tools-->>Agent: Append tool result to messages

    Note over Agent,RAG: Step 2 — Chain weather (MCP) + policy search (ChromaDB)
    Agent->>LLM: stream_chat(messages, all_tools)
    LLM-->>Agent: tool_calls -> get_city_weather("Bangalore") & search_knowledge_base("maternity leave")
    Agent->>Tools: run_tool("get_city_weather", city="Bangalore")
    Tools->>MCP: call_tool("get_city_weather")
    MCP-->>Tools: "Bangalore: 26°C"
    Agent->>Tools: run_tool("search_knowledge_base", query="maternity leave")
    Tools->>RAG: search("maternity leave", top_k=3)
    RAG-->>Tools: Top 3 chunks + citation (leave_policy.txt #2)
    Tools-->>Agent: Append both tool results to messages

    Note over Agent,LLM: Step 3 — Stream final grounded answer
    Agent->>LLM: stream_chat(messages, all_tools)
    LLM-->>User: Streams cited answer live
    LLM-->>Agent: No more tool calls -> break loop

    Note over Agent,Mem: Phase 3 — Atomic Persistence
    Agent->>Mem: save_chat(chat_file_path, messages)
    Mem->>Mem: Write .tmp file -> os.replace() to chats/*.json
```

---

### 3. RAG Indexing & Retrieval Flow

```mermaid
flowchart TB
    subgraph OFFLINE["Offline Indexing (Runs Once)"]
        direction LR
        D1["knowledge_base/*.txt<br/>7 Docs"] --> D2["Paragraph Chunker<br/>split on blank lines"]
        D2 --> D3["Metadata Tagging<br/>source + chunk_id"]
        D3 --> D4["all-MiniLM-L6-v2<br/>Embeddings"]
        D4 --> DB[("ChromaDB<br/>chroma_db/")]
    end

    subgraph ONLINE["Online Query (Per Search Tool Call)"]
        direction LR
        Q1["User Query"] --> Q2["Embed Query"]
        Q2 --> Q3["Cosine Search<br/>top_k = 3"]
        Q3 --> Q4["Format Citations<br/>Source + Chunk ID"]
        Q4 --> Q5["Return to Agent"]
    end

    DB -.-> Q3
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
