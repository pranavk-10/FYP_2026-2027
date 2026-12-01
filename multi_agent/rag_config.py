"""Guideline retrieval settings shared by rag_setup.py (building the index) and the Evidence-Checker (searching it).

The index and the search queries must use the same embedding model, so both read it from here.
Embeddings are computed by Pinecone itself (Pinecone Inference), so only PINECONE_API_KEY is needed.

To go back to the old Mistral index (if a working MISTRAL_API_KEY is available), set in .env:
    RAG_INDEX_NAME=medical-knowledge-base
    RAG_EMBEDDINGS=mistral
"""
import os

from dotenv import load_dotenv

load_dotenv()

INDEX_NAME = os.environ.get("RAG_INDEX_NAME", "medical-knowledge-base-e5")
EMBEDDINGS = os.environ.get("RAG_EMBEDDINGS", "pinecone").lower()   # "pinecone" or "mistral"
PINECONE_EMBED_MODEL = "multilingual-e5-large"                       # 1024 dimensions
DIMENSION = 1024

# Shown in the report and given to the Evidence-Checker when no passages could be retrieved
RETRIEVAL_UNAVAILABLE = "GUIDELINE_RETRIEVAL_UNAVAILABLE"


def get_embeddings():
    """Embedding model for both documents and queries."""
    if EMBEDDINGS == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        return MistralAIEmbeddings(model="mistral-embed")
    from langchain_pinecone import PineconeEmbeddings
    return PineconeEmbeddings(model=PINECONE_EMBED_MODEL, pinecone_api_key=os.environ.get("PINECONE_API_KEY"))
