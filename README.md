# AI Agent with Ollama, ChromaDB RAG & FastMCP

A local, privacy-first **AI Agent** built from scratch in Python using **Ollama** (OpenAI-compatible API), **ChromaDB** for Retrieval-Augmented Generation (RAG), and **FastMCP** (Model Context Protocol) for dynamic tool discovery — without relying on black-box agent frameworks like LangChain.

---

## High-Level Design (HLD)

### 1. System Architecture Diagram

```mermaid
flowchart TB
    subgraph CLI["User & CLI Interface (simp_ai.py)"]
        U["User Terminal Input"]
        CMD["Slash Command Router<br/>(/new, /chats, /resume, exit)"]
        OUT["Token-by-Token Stream Renderer"]
    end

    subgraph CORE["Agent Orchestration Core (simp_ai.py)"]
        HIST["In-Memory Conversation State<br/>(SYSTEM_MESSAGE + messages[])"]
        LOOP["Multi-Step Agent Loop<br/>(MAX_STEPS = 5 guard)"]
        REASM["Streamed Tool-Call Delta Reassembler<br/>(joins split JSON chunks by index)"]
    end

    subgraph LLM_LAYER["Local LLM Inference"]
        OLLAMA["Ollama Server<br/>(OpenAI-Compatible /v1/chat/completions)"]
    end

    subgraph TOOLS_LAYER["Hybrid Tool Execution Layer (tools.py)"]
        DISC["Dynamic Tool Loader<br/>(load_all_tools + schema converter)"]
        ROUTER{"Tool Router<br/>(run_tool)"}
    end

    subgraph MCP_LAYER["MCP Server Process (stdio IPC)"]
        FASTMCP["mcp_servers/utility_server.py<br/>(FastMCP Server)"]
        T1["get_current_time()"]
        T2["get_user_city()"]
        T3["get_city_weather(city)"]
        WTTR["External API: wttr.in"]
    end

    subgraph RAG_LAYER["Local RAG Pipeline (rag.py)"]
        SEARCH["search(query, top_k=3)"]
        CHROMA[("ChromaDB PersistentClient<br/>(chroma_db/ • Cosine Space)")]
        EMBED["Built-in ONNX Embedder<br/>(all-MiniLM-L6-v2)"]
        KB[("knowledge_base/*.txt<br/>(7 Company Policy & Tech Docs)")]
    end

    subgraph PERSIST["Persistence, Logging & Evaluation"]
        MEM["memory.py<br/>(Atomic .tmp -> os.replace + Validation)"]
        CHATS[("chats/*.json")]
        LOG["utilities/utilities.py<br/>(DEBUG Trace Logger)"]
        EVAL["eval_rag.py<br/>(Hit@1, Hit@3, MRR Benchmark)"]
    end

    U --> CMD
    CMD -->|Normal Query| HIST
    CMD -->|/chats, /resume| MEM
    HIST --> LOOP
    LOOP -->|messages + all_tools| OLLAMA
    OLLAMA -->|Text Deltas| OUT
    OLLAMA -->|Tool-Call Deltas| REASM
    REASM -->|Structured tool_calls[]| ROUTER

    DISC -->|list_tools() at startup| FASTMCP
    DISC -->|all_tools[]| LOOP

    ROUTER -->|MCP Tool| FASTMCP
    FASTMCP --> T1
    FASTMCP --> T2
    FASTMCP --> T3 --> WTTR

    ROUTER -->|Local Tool: search_knowledge_base| SEARCH
    SEARCH --> EMBED --> CHROMA
    KB -->|Chunked on first run| EMBED

    ROUTER -->|Tool Result -> role: tool| HIST
    LOOP -->|Final Answer / MAX_STEPS| MEM --> CHATS
    LOOP -.->|DEBUG=True| LOG
    ROUTER -.->|DEBUG=True| LOG
    EVAL -->|Tests 14 Ground-Truth Queries| SEARCH
```

---

### 2. Complete End-to-End Request Flow (Sequence Diagram)

This diagram traces the exact lifecycle from app startup to a multi-step chained query (e.g., *"What is the weather in my city and what is our maternity leave policy?"*) and final disk persistence.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as simp_ai.py (Agent Loop)
    participant Tools as tools.py (Hybrid Router)
    participant MCP as utility_server.py (FastMCP)
    participant RAG as rag.py (ChromaDB)
    participant LLM as Ollama LLM
    participant Mem as memory.py (JSON Store)

    rect rgb(235, 245, 255)
        Note over Agent,Mem: Phase 1: Startup, Indexing & Dynamic Tool Discovery
        Agent->>RAG: Import rag -> init_vector_store()
        alt chroma_db/ is empty
            RAG->>RAG: Load 7 .txt files -> split by "\n\n" -> embed & persist 59 chunks
        else chroma_db/ already indexed
            RAG-->>Agent: Loaded 59 chunks from disk
        end
        Agent->>MCP: Open stdio connection (async with Client)
        Agent->>Tools: load_all_tools(mcp_client)
        Tools->>MCP: list_tools()
        MCP-->>Tools: [get_current_time, get_user_city, get_city_weather]
        Tools->>Tools: Convert MCP schemas -> OpenAI format + merge LOCAL_TOOLS
        Tools-->>Agent: all_tools (4 tools) + mcp_tool_names (3 names)
        Agent->>Mem: list_chats() -> offer to resume last session
    end

    rect rgb(240, 255, 240)
        Note over User,LLM: Phase 2: Multi-Step Streaming Agent Loop (up to MAX_STEPS = 5)
        User->>Agent: "Weather in my city + maternity leave policy?"
        Agent->>Agent: Append {role: "user", content: ...} to messages

        Note over Agent,LLM: Step 1 — Model discovers user's city first
        Agent->>LLM: stream_chat(messages, all_tools)
        LLM-->>Agent: Streamed tool_call: get_user_city()
        Agent->>Agent: Append assistant message with tool_calls payload
        Agent->>Tools: run_tool("get_user_city", {})
        Tools->>MCP: call_tool("get_user_city", {})
        MCP-->>Tools: "Bangalore"
        Tools-->>Agent: Append {role: "tool", content: "Bangalore"}

        Note over Agent,RAG: Step 2 — Model chains weather (MCP) + policy lookup (Local RAG)
        Agent->>LLM: stream_chat(messages, all_tools)
        LLM-->>Agent: Streamed tool_calls: get_city_weather("Bangalore") & search_knowledge_base("maternity leave")
        Agent->>Tools: run_tool("get_city_weather", {"city": "Bangalore"})
        Tools->>MCP: call_tool("get_city_weather", {"city": "Bangalore"})
        MCP-->>Tools: "Bangalore: 26°C"
        Agent->>Tools: run_tool("search_knowledge_base", {"query": "maternity leave"})
        Tools->>RAG: search("maternity leave", top_k=3)
        RAG-->>Tools: Top 3 chunks + scores + metadata (leave_policy.txt #2)
        Tools-->>Agent: Append both {role: "tool"} results to messages

        Note over Agent,LLM: Step 3 — Final grounded answer
        Agent->>LLM: stream_chat(messages, all_tools)
        LLM-->>User: Streams tokens live ("Bangalore is 26°C. Maternity leave is 26 weeks (leave_policy.txt #2).")
        LLM-->>Agent: tool_calls = [] -> break out of MAX_STEPS loop
    end

    rect rgb(255, 248, 235)
        Note over Agent,Mem: Phase 3: Atomic Persistence
        Agent->>Agent: Append final {role: "assistant", content: full_response}
        Agent->>Mem: save_chat(chat_file_path, messages[1:])
        Mem->>Mem: Write chats/<timestamp>.json.tmp -> os.replace() atomically
        Mem-->>Agent: Return saved chat_file_path
    end
```

---

### 3. RAG Indexing & Retrieval Flow

```mermaid
flowchart LR
    subgraph OFFLINE["Indexing Flow (Runs Once)"]
        D1["knowledge_base/*.txt<br/>(7 Documents)"] --> D2["Paragraph Chunker<br/>(split on blank lines)"]
        D2 --> D3["Attach Metadata<br/>(source, chunk_id)"]
        D3 --> D4["Embed with<br/>all-MiniLM-L6-v2"]
        D4 --> DB[("ChromaDB<br/>chroma_db/")]
    end

    subgraph ONLINE["Query Flow (Per Search Tool Call)"]
        Q1["User Query"] --> Q2["Embed Query<br/>(same model)"]
        Q2 --> Q3["Cosine Similarity Search<br/>(top_k = 3)"]
        DB --> Q3
        Q3 --> Q4["Format Cited Context<br/>(Source: file | Chunk ID: n)"]
        Q4 --> Q5["Return to Agent Loop"]
    end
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
