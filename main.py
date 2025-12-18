import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions

# Initialize FastAPI app
app = FastAPI(title="Modular RAG Service", version="1.0.0")

# Configuration
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Initialize ChromaDB Client
# Using PersistentClient for local storage
client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

# Initialize Embedding Function
# Using the default SentenceTransformer embedding function which uses all-MiniLM-L6-v2 by default
# This runs on CPU by default if no CUDA device is found.
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL_NAME
)

# Pydantic Models
class AddDocumentsRequest(BaseModel):
    domain: str
    documents: List[str]
    ids: List[str]

class SearchRequest(BaseModel):
    domain: str
    query: str
    n_results: Optional[int] = 5

class SearchResult(BaseModel):
    ids: List[List[str]]
    distances: List[List[float]]
    documents: List[List[str]]
    metadatas: Optional[List[List[dict]]]

@app.post("/add")
async def add_documents(request: AddDocumentsRequest):
    try:
        # Get or create collection for the specific domain
        collection = client.get_or_create_collection(
            name=request.domain,
            embedding_function=embedding_func
        )
        
        if len(request.documents) != len(request.ids):
            raise HTTPException(status_code=400, detail="Number of documents and IDs must match.")

        # Add documents to the collection
        collection.add(
            documents=request.documents,
            ids=request.ids
        )
        
        return {"status": "success", "message": f"Added {len(request.documents)} documents to domain '{request.domain}'."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search_documents(request: SearchRequest):
    try:
        try:
            collection = client.get_collection(
                name=request.domain,
                embedding_function=embedding_func
            )
        except ValueError:
             raise HTTPException(status_code=404, detail=f"Domain '{request.domain}' not found.")

        results = collection.query(
            query_texts=[request.query],
            n_results=request.n_results
        )
        
        return results
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
