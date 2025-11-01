from langchain_openai import  OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings  = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

documents = [
    "The capital of France is Paris.",
    "The capital of Germany is Berlin.",
    "The capital of Italy is Rome.",
    "The capital of Spain is Madrid.",
    "The capital of India is New Delhi."]

query = 'Tell me about the capital of Italy.'

doc_embeddings =embeddings.embed_documents(documents)
query_embeddings = embeddings.embed_query(query)

similarity_scores = cosine_similarity([query_embeddings], doc_embeddings)
index, score = sorted(list(enumerate(similarity_scores)),key=lambda x:x[1])[-1]

print(query)
print(documents[index])
print(f"Similarity Score is {score}")