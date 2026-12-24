from datetime import datetime
import requests
import json
import os
from utilities.utilities import log


def run_tool(tool_call):
    tool_name=tool_call.function.name
    func_args={}
    
    try:
        func_args=json.loads(tool_call.function.arguments or "{}")
        log(f"Calling tool {tool_name} with arguments: {func_args}")
        tool_function=FUNCTION_NAME_TO_FUNCTION_MAP[tool_name]
        tool_response=tool_function(**func_args)
    except Exception as e:
        tool_response=f"Error calling tool {tool_name}: {str(e)}"
    log(f"  Tool {tool_name} returned: {tool_response}")
    
    return str(tool_response)

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status() #This will raise HTTPError if something goes wrong
    return response.text

def get_user_city():
    return "Bangalore"


#TOOLS = [{}, {}, {}]
TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : { "type" : "object", "properties" : {}},
        },
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Returns the current weather for a given city.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "City to get the weather for.",
                    }
                },
                "required": ["city"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Returns the city where the user lives. Use this when the user says 'my city', 'my Home', 'where I live' or 'my location' without naming the city.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_user_city" : get_user_city
}