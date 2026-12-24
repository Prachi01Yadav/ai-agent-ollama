import json
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION_MAP
import os
from utilities.utilities import log
from tools import run_tool

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

messages = []

MAX_STEPS=5
#Safety limit to avoid infinite loops in case of tool calling
messages.append({"role": "system", "content": "You are a helpful assistant. Respond within 10 words always."})

while True:
    user_input=input("\nPrachi: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting...")
        break
    messages.append({"role": "user", "content": user_input})
    #Chained tool calling
    for step in range(MAX_STEPS):
        responses=client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS
        )
        msg=responses.choices[0].message
        if not msg.tool_calls:
            break
        log(f"Step {step+1}: model requested  {len(msg.tool_calls)} tool calls.")
        messages.append(msg)
        
        for tool_call in msg.tool_calls:
            result=run_tool(tool_call)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(result)})
            
            
    else:
        #In python else after a for loop executes if the loop was not broken, meaning we reached MAX_STEPS
        messages.append({"role": "assistant", "content": "Reached maximum steps. Please refine your query."})
        print("\nAssistant: Reached maximum steps. Please refine your query.")
        continue
        
    messages.append({"role": "assistant", "content": msg.content})  
    
    print(f"\nAssistant: {msg.content}")