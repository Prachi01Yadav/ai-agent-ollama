from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response=client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=["I am Prachi Yadav","Cutie she is"]
)

for i, emb in enumerate(response.data):
    print(f"Embedding {i} length: {len(emb.embedding)}")