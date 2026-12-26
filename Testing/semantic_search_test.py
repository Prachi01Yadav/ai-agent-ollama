from openai import OpenAI
import os
import numpy
from dotenv import load_dotenv

load_dotenv()

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


def get_embeddings(texts):
    response=client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=texts
    )

    return response.data[0].embedding

def cosine_similarity(vec_a, vec_b):
    dot_prod=numpy.dot(vec_a, vec_b)
    lenA=numpy.linalg.norm(vec_a)
    lenB=numpy.linalg.norm(vec_b)
    
    return dot_prod/(lenA * lenB)


text1="Days are bright"
text2="Nights are dark"
text3="I love cake"
text4="Java is a Programming Language"
text5="Python is used for Web Development, Data Science, Machine Learning, and Artificial Intelligence"

emb1=get_embeddings([text1])
emb2=get_embeddings([text2])
emb3=get_embeddings([text3])
emb4=get_embeddings([text4])
emb5=get_embeddings([text5])

similarity1=cosine_similarity(emb1, emb2)
similarity2=cosine_similarity(emb1, emb3)
similarity3=cosine_similarity(emb2, emb3)
similarity4=cosine_similarity(emb1, emb4)
similarity5=cosine_similarity(emb3, emb5)

print(f"Similarity between '{text1}' and '{text2}': {similarity1}")
print(f"Similarity between '{text1}' and '{text3}': {similarity2}")
print(f"Similarity between '{text2}' and '{text3}': {similarity3}")
print(f"Similarity between '{text1}' and '{text4}': {similarity4}")
print(f"Similarity between '{text3}' and '{text5}': {similarity5}")
print(f"Similarity between '{text1}' and '{text5}': {cosine_similarity(emb1, emb5)}")
