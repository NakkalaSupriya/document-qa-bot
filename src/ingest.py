import os
import chromadb
import google.generativeai as genai

from pypdf import PdfReader
from docx import Document

from config import (
    GEMINI_API_KEY,
    DB_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

genai.configure(api_key=GEMINI_API_KEY)


def get_embedding(text):
    response = genai.embed_content(
        model="models/text-embedding-004",
        content=text
    )

    return response["embedding"]


def extract_pdf_pages(file_path):

    pages = []
    filename = os.path.basename(file_path)

    try:
        reader = PdfReader(file_path)

        for i, page in enumerate(reader.pages):

            text = page.extract_text()

            if text and text.strip():
                pages.append({
                    "text": text,
                    "metadata": {
                        "source": filename,
                        "page": i + 1
                    }
                })

    except Exception as e:
        print(f"Error reading PDF {filename}: {e}")

    return pages


def extract_docx(file_path):

    filename = os.path.basename(file_path)

    try:

        doc = Document(file_path)

        text = "\n".join(
            para.text
            for para in doc.paragraphs
            if para.text.strip()
        )

        return [{
            "text": text,
            "metadata": {
                "source": filename,
                "page": 1
            }
        }]

    except Exception as e:

        print(f"Error reading DOCX {filename}: {e}")
        return []


def load_documents(data_folder="data"):

    documents = []

    if not os.path.exists(data_folder):
        print("Data folder not found")
        return documents

    for file in os.listdir(data_folder):

        if file.startswith("~$"):
            continue

        path = os.path.join(data_folder, file)

        if not os.path.isfile(path):
            continue

        if os.path.getsize(path) == 0:
            continue

        if file.lower().endswith(".pdf"):
            documents.extend(extract_pdf_pages(path))

        elif file.lower().endswith(".docx"):
            documents.extend(extract_docx(path))

    return documents


def chunk_documents(docs):

    chunks = []

    for doc in docs:

        text = doc["text"]
        metadata = doc["metadata"]

        start = 0

        while start < len(text):

            end = min(
                start + CHUNK_SIZE,
                len(text)
            )

            chunks.append({
                "text": text[start:end],
                "metadata": metadata
            })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def save_to_chroma(chunks):

    if not chunks:
        print("No chunks to save")
        return

    client = chromadb.PersistentClient(path=DB_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
        print("Old collection deleted")
    except:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME
    )

    documents = []
    metadatas = []
    ids = []
    embeddings = []

    for i, chunk in enumerate(chunks):

        documents.append(chunk["text"])
        metadatas.append(chunk["metadata"])
        ids.append(f"chunk_{i}")

        embeddings.append(
            get_embedding(chunk["text"])
        )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"Indexed {len(chunks)} chunks successfully")


if __name__ == "__main__":

    print("Loading documents...")
    documents = load_documents()

    print(f"Loaded {len(documents)} document(s)")

    print("Chunking documents...")
    chunks = chunk_documents(documents)

    print(f"Created {len(chunks)} chunks")

    print("Saving to ChromaDB...")
    save_to_chroma(chunks)

    print("Done!")