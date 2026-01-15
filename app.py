from fastapi import FastAPI
import chromadb
from ollama import Client
import os
import logging
import uuid

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:\t%(message)s"
)

MODEL_NAME = os.getenv("MODEL_NAME", "tinyllama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")

logging.info(f"Using model: {MODEL_NAME}")
logging.info(f"Ollama Host: {OLLAMA_HOST}")

# Create Ollama Client
ollama_client = Client(host=OLLAMA_HOST)

app = FastAPI()
chroma = chromadb.PersistentClient(path="./db")
collection = chroma.get_or_create_collection(name="docs")


@app.get("/")
def read_root():
    return {"status": "FastAPI is running"}


@app.post("/query")
def query(q: str):
    logging.info(f"Query Asked: {q}")

    # Query vector store
    results = collection.query(
        query_texts=[q],
        n_results=1
    )

    if results and results["documents"][0]:
        context = results["documents"][0][0]
    else:
        context = "No relevant context found."

    # LLM call
    response = ollama_client.generate(
        model=MODEL_NAME,
        prompt=f"Context: {context}\n\nQuestion: {q}\n\nAnswer clearly and concisely."
    )

    return {"answer": response["response"]}


@app.post("/add")
def add_content(text: str):
    try:
        doc_id = str(uuid.uuid4())
        logging.info(f"Adding document with ID: {doc_id}")

        collection.add(
            documents=[text],
            ids=[doc_id]
        )

        return {"status": "Content added successfully"}

    except Exception as e:
        return {"status": "Error adding content", "error": str(e)}
