from datetime import datetime
import requests
from fastmcp import FastMCP

mcp = FastMCP("Utility Server")


@mcp.tool()  # Convert this method into a Standard MCP Server tool
def get_current_time() -> str:
    """Returns the current date and time as a formatted string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@mcp.tool()
def get_user_city() -> str:
    """Returns the city where the user lives. Use this when the user says 'my city', 'my home', 'where I live', or 'my location' without naming the city."""
    return "Bangalore"


@mcp.tool()
def get_city_weather(city: str) -> str:
    """Returns the current weather for a given city."""
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text.strip()


if __name__ == "__main__":
    mcp.run(show_banner=False)
