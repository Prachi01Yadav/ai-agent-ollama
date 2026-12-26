import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy
import json

load_dotenv() #initialise env

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL=os.getenv("EMBED_MODEL")
KB_FOLDER=os.getenv("KB_FOLDER")
VECTOR_STORE_FILE=os.getenv("VECTOR_STORE_FILE")


#Load the documents
def load_documents(kb_folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(kb_folder)):
        if filename.endswith(".txt"):
            path=os.path.join(kb_folder, filename)
            with open(path, 'r', encoding='utf-8') as f:
                documents.append(
                    {
                        "source": filename,
                        "text": f.read()
                    }
                )
    return documents

#Get embeddings for a given text
def get_embedding(text):
    response=client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

#Cosine similarity function
def cosine_similarity(vec1, vec2):
    dot_product=numpy.dot(vec1, vec2)
    lenA=numpy.linalg.norm(vec1)
    lenB=numpy.linalg.norm(vec2)
    return dot_product / (lenA * lenB)

#Add embeddings in the chunks
def add_embeddings(chunks):
    for chunk in chunks:
        vector=get_embedding(chunk["text"])
        chunk["vector"]=vector
    return chunks
        
#Search method- to search top k chunks for a user query
def search(query, chunks, top_k=3):
    query_vector=get_embedding(query)
    
    results=[]
    for chunk in chunks:
       score=cosine_similarity(query_vector, chunk["vector"])
       results.append(
              {
                    "score":float(score),
                    "source":chunk["source"],
                    "text":chunk["text"],
                    "size":len(chunk["text"]),
                    "chunk_id":chunk["chunk_id"]
                }
        )
    results.sort(key=lambda x: x["score"], reverse=True)
    
    return results[:top_k]

##testing method
def test_search(user_query,chunks,top_k=3):
    print(f"Searching for: {user_query}")
    results=search(user_query, chunks, top_k)
    
    for r in results:
        print(f"Score: {r['score']:.2f}, Source: {r['source']}, Size: {r['size']} characters")
        print(f"Text: {r['text'][:200]}...\n")  # Print first 200 characters of the text
   

#Takes one file and create multiple documents from it. One section = One chunk
def chunk_document(document):
    chunks=[]
    chunk_id=0
    for part in document["text"].split("\n\n"):
        if part.strip():  # Ignore empty parts
            if part:
                chunks.append(
                    {
                        "source": document["source"],
                        "text": part.strip(),
                        "chunk_id": chunk_id,
                        "vector": None  # Placeholder for the embedding vector
                    }
                )
                chunk_id+=1
    return chunks

def create_chunks():
    documents=load_documents(KB_FOLDER)
    chunks=[]
    
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks   

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)
      
def load_vector_store():
    with open(VECTOR_STORE_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)
    
chunks=[]

if os.path.exists(VECTOR_STORE_FILE):
    chunks=load_vector_store()
    print(f"Loaded {len(chunks)} chunks from the vector store.")
else:
    chunks=create_chunks()
    chunks=add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Created and saved {len(chunks)} chunks to the vector store.")

print(f"We have added {len(chunks)} chunks to the knowledge base.")

user_query="What are the benefits of Maternity leave?"
test_search(user_query, chunks, top_k=3)
