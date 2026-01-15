import chromadb

client = chromadb.PersistentClient(path = "./db")
collection = client.get_or_create_collection(name="docs")

with open("k8s.txt", "r") as file:
    document_text = file.read()
    
collection.add(
    documents=[document_text],
    ids = ["k8s_doc_1"]
)

print("Document added to the collection.")