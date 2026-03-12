from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import shutil
import os
from .rag import RAGService # Importing your class from rag.py

app = FastAPI()

# Initialize the Brain (this happens once when server starts)
rag_service = RAGService()

# Define the data model for the chat request
class QueryRequest(BaseModel):
    query: str

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Endpoint to upload a PDF file.
    It saves the file and triggers the ingestion process.
    """
    # 1. Save the file locally
    file_location = f"data/{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # 2. Trigger the AI ingestion
    rag_service.ingest_data(file_location)
    
    return {"filename": file.filename, "status": "Ingestion Complete"}

@app.post("/chat")
async def chat(request: QueryRequest):
    """
    Endpoint to ask questions.
    """
    answer = rag_service.query(request.query)
    return {"answer": answer}

# Root endpoint just to check if server is running
@app.get("/")
def read_root():
    return {"message": "Insight RAG API is running!"}