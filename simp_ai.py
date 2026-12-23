from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="dummy_key"  # any text works for Ollama
)

responses=client.chat.completions.create(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Hello LLM"
        }
    ]
)

print(responses.choices[0].message.content)