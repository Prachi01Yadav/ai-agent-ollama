import json
from types import SimpleNamespace
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION_MAP
import os
from utilities.utilities import log
from tools import run_tool
from memory import list_chats
from memory import load_chat
from memory import save_chat

# Load BASE_URL, API_KEY and MODEL from .env, so settings stay out of the code
load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

# The model remembers nothing between requests, so we send the whole history each time
messages = []

MAX_STEPS=5
#Safety limit to avoid infinite loops in case of tool calling
SYSTEM_MESSAGE={
        "role": "system",
        "content": (
            "You are a helpful, humble assistant for Zorvex Technologies employees. "
            "Answer general questions (programming, science, advice) from your own knowledge. "
            "Use get_current_time, get_city_weather and get_user_city only for the current time, "
            "the weather, or the user's city. "
            "For ANY question about Zorvex or 'my organisation/company' (policies, benefits, "
            "leave, medical cover, HR, hiring, tech processes, incident reports, travel expenses), "
            "your first action is ALWAYS to call search_knowledge_base. Never reply before calling it. "
            "Then answer ONLY from the returned text and cite the source like (leave_policy.txt #3). "
            "Only if you have called the tool and the returned text lacks the answer, say: "
            "I could not find this in the knowledge base. "
            "Always answer under 50 words"
        ),
    }


# Sends the history to the model and prints the reply as it arrives,
# so the user does not wait for the whole answer.
# Returns the full text (for history) and any tools the model wants to run.
def stream_chat(messages):
    
    full_response=""
    calls={}  # index -> tool call, because one reply can request several tools
    label_printed=False
    
    
    #Streaming started
    
    try:
        stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS,  # tells the model which tools it may ask for
            stream=True,
            reasoning_effort="none"
        )
        for chunk in stream:
            # Some servers send chunks with no choices
            if not chunk.choices:
                continue
            
            delta=chunk.choices[0].delta  # only the new piece, not the whole reply
            
            if delta.content:
                # Print the "Assistant:" label once, before the first piece of text
                if not label_printed:
                    print("\n🤖 Assistant: ", end="", flush=True)
                    label_printed=True
                print(delta.content, end="", flush=True)
                full_response+=delta.content
            
            # A tool call can arrive split across chunks, so join the pieces by index
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\nStreaming stopped by you.")
        calls={} # reset calls if interrupted, so we don't try to run partial tool calls
                
    # Keep the tools in the order the model asked for them
    tool_calls=[calls[key] for key in sorted(calls)]
    return full_response,tool_calls


# Converts our tool call objects into the dictionary format the API expects
# when we send them back as part of the history
def build_tool_calls_payload(tool_calls):
    payload=[]
    for tool_call in tool_calls:
        payload.append({
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        })
    return payload


messages = [SYSTEM_MESSAGE]

chat_file_path = None   # None means a new chat that is not saved yet


# Print the saved chats as a numbered list
def show_chats(chats):
    chat_number = 1
    for chat in chats:
        title = chat["title"]
        count = chat["count"]
        updated = chat["updated"]

        print(f"{chat_number}. {title} - {count} messages (Last updated: {updated})")
        chat_number += 1

#Before starting chat, offer the user to resume the last saved chat

# Before starting the chat, offer the user to resume the last message
existing_chats = list_chats()

if existing_chats:
    last_chat = existing_chats[0]
    answer = input(f"Continue your last chat \"{last_chat['title']}\"? (y/n): ")

    if answer == "y":
        data = load_chat(last_chat["path"])
        if data is not None:
            messages = [SYSTEM_MESSAGE] + data["messages"]
            chat_file_path = last_chat["path"]
            print(f"Resumed: {last_chat['title']} ({len(data['messages'])} messages)")
        

# Chat loop: one pass for each message from the user
while True:
    user_input=input("\n👧 Prachi: ")

    if user_input.lower() in ["exit", "quit","Bye"]:
        print("Exiting...")
        break
    
    # Now, user can also give commands like /new , /chats, /resume, /NEW, /CHATS, /RESUME

    command = user_input.strip().lower()

    if command == "/new":
        messages = [SYSTEM_MESSAGE]
        chat_file_path = None
        print("Started a new chat. The old one is still saved.")
        continue

    if command == "/chats":
        chats = list_chats()
        if chats:
            show_chats(chats)
        else:
            print("No saved chats yet.")
        continue

    if command == "/resume":
        chats = list_chats()
        if not chats:
            print("No chats to resume.")
            continue

        show_chats(chats)
        choice = input("Enter the Chat number to resume (Press Enter to cancel): ")
        choice = choice.strip()

        if not choice:
            continue

        if not choice.isdigit() or not (1 <= int(choice) <= len(chats)):
            print("Cancelled. Invalid Choice.")
            continue

        picked_chat = chats[int(choice) - 1]
        data = load_chat(picked_chat["path"])
        if data is None:
            print("That chat could not be loaded.")
            continue

        messages = [SYSTEM_MESSAGE] + data["messages"]
        chat_file_path = picked_chat["path"]
        print(f"Resumed: {picked_chat['title']} ({len(data['messages'])} messages)")
        continue
    
    #Now user can also give commands like /new /resume,  etc
    messages.append({"role": "user", "content": user_input})
    
    #Chained tool calling
    # The model may need one tool's result before asking for the next one
    for step in range(MAX_STEPS):
        full_response,tool_calls=stream_chat(messages)
        
        # No tool requested means this is the final answer
        if not tool_calls:
            break
        log(f"Step {step+1}: model requested  {len(tool_calls)} tool calls.")
        
        # Record what the model asked for, so the results below can be matched to it
        messages.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)
        })
        
        # The model cannot run code itself, so we run each tool and send back the result
        for tool_call in tool_calls:
            result=run_tool(tool_call)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(result)})
            
        else:
            #In python else after a for loop executes if the loop was not broken, meaning we reached MAX_STEPS
            messages.append({"role": "assistant", "content": "Reached maximum steps. Please refine your query."})
            print("\n🤖 Assistant: Reached maximum steps. Please refine your query.")
            chat_file_path = save_chat(chat_file_path, messages[1:])  # ADDED
            continue
        
    # Save the final answer so follow-up questions have context
    messages.append({"role": "assistant", "content": full_response})
    chat_file_path = save_chat(chat_file_path, messages[1:])  # ADDED
    print()
    
    
