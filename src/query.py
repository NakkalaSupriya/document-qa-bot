import google.generativeai as genai
import chromadb

from chromadb.utils.embedding_functions import (
    GoogleGenerativeAiEmbeddingFunction
)

from config import (
    GEMINI_API_KEY,
    DB_PATH,
    COLLECTION_NAME
)

genai.configure(api_key=GEMINI_API_KEY)


def query_rag_pipeline(user_query, k=3):

    client = chromadb.PersistentClient(path=DB_PATH)

    embedding_fn = GoogleGenerativeAiEmbeddingFunction(
        api_key=GEMINI_API_KEY
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )

    results = collection.query(
        query_texts=[user_query],
        n_results=k
    )

    contexts = []

    for doc, meta in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        contexts.append(
            f"[Source: {meta['source']}]\n{doc}"
        )

    context = "\n\n".join(contexts)

    prompt = f"""
Use only the context below.

Context:
{context}

Question:
{user_query}
"""

    model = genai.GenerativeModel("gemini-1.5-flash")

    response = model.generate_content(prompt)

    return response.text