import json
from rag import search
from utilities.utilities import log


def search_knowledge_base(query):
    results = search(query, top_k=3)

    log(f"📚 Knowledge Base Search: {query}")
    for r in results:
        log(f"  {r['score']:.2f} - {r['source']} #{r['chunk_id']}")

    blocks = []
    for r in results:
        header = f"Source: {r['source']} | Chunk ID: {r['chunk_id']}"
        blocks.append(f"{header}\n{r['text']}")

    return "\n\n".join(blocks)


# Local tools that run directly inside this process (not over MCP)
LOCAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Searches the company's knowledge base for relevant information based on the user's query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's query to search in the knowledge base.",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

LOCAL_TOOL_MAP = {
    "search_knowledge_base": search_knowledge_base,
}


# Convert a FastMCP tool object into the dictionary format OpenAI/Ollama expects
def mcp_tool_to_openai_schema(tool):
    parameters = (
        getattr(tool, "input_schema", None)
        or getattr(tool, "inputSchema", None)
        or {"type": "object", "properties": {}}
    )
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": parameters,
        },
    }


# Extract plain text from an MCP tool result
def mcp_result_to_text(result):
    parts = []
    for item in result.content:
        if getattr(item, "type", None) == "text":
            parts.append(item.text)
    return "\n".join(parts).strip()


# Ask the MCP server for its tools and combine them with our local tools
async def load_all_tools(mcp_client):
    mcp_tools = await mcp_client.list_tools()
    mcp_schemas = [mcp_tool_to_openai_schema(t) for t in mcp_tools]
    mcp_tool_names = {t.name for t in mcp_tools}
    all_tools = LOCAL_TOOLS + mcp_schemas
    return all_tools, mcp_tool_names


# Run a tool call — routes to MCP server if it's an MCP tool, otherwise runs locally
async def run_tool(tool_call, mcp_client, mcp_tool_names):
    tool_name = tool_call.function.name

    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"Calling tool {tool_name} with arguments: {func_args}")

        if tool_name in mcp_tool_names:
            result = await mcp_client.call_tool(tool_name, func_args)
            tool_response = mcp_result_to_text(result)
        elif tool_name in LOCAL_TOOL_MAP:
            tool_response = LOCAL_TOOL_MAP[tool_name](**func_args)
        else:
            tool_response = f"Error: unknown tool '{tool_name}'"
    except Exception as e:
        tool_response = f"Error calling tool {tool_name}: {str(e)}"

    log(f"  Tool {tool_name} returned: {tool_response}")
    return str(tool_response)
