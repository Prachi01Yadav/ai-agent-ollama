import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy

load_dotenv() #initialise env

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL=os.getenv("EMBED_MODEL")
KB_FOLDER=os.getenv("KB_FOLDER")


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

#Add embeddings in the documents
def add_embeddings(documents, embed_model):
    for doc in documents:
        vector=get_embedding(doc["text"])
        doc["vector"]=vector
    return documents
        
#Search method- to search top k documents for a user query
def search(query, documents, top_k=3):
    query_vector=get_embedding(query)
    
    results=[]
    for doc in documents:
       score=cosine_similarity(query_vector, doc["vector"])
       results.append(
              {
                    "score":float(score),
                    "source":doc["source"],
                    "text":doc["text"],
                    "size":len(doc["text"])
                }
        )
    results.sort(key=lambda x: x["score"], reverse=True)
    
    return results[:top_k]

##testing method
def test_search(user_query,documents,top_k=3):
    print(f"Searching for: {user_query}")
    results=search(user_query, documents, top_k)
    
    for r in results:
        print(f"Score: {r['score']:.2f}, Source: {r['source']}, Size: {r['size']} characters")
        print(f"Text: {r['text'][:200]}...\n")  # Print first 200 characters of the text
        
        
#Start testing
documents=load_documents(KB_FOLDER)
documents=add_embeddings(documents, EMBED_MODEL)

print("Documents loaded and embeddings added. Ready for search.")
print(f"We have added {len(documents)} documents to the knowledge base.")

user_query="How many days will i get maternity leave?"
test_search(user_query, documents, top_k=3)
