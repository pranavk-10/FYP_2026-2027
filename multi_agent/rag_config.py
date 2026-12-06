"""Guideline retrieval settings shared by the index builders (rag_build_kb.py for v2, rag_setup.py for the v1
WHO index) and the Evidence-Checker (searching it).

The index and the search queries must use the same embedding model, so both read it from here.
Embeddings are computed by Pinecone itself (Pinecone Inference), so only PINECONE_API_KEY is needed.

To go back to the v1 WHO index, set in .env:
    RAG_INDEX_NAME=medical-knowledge-base-e5
    RAG_MIN_RELEVANCE=0
and for the old Mistral copy (needs a working MISTRAL_API_KEY) also RAG_INDEX_NAME=medical-knowledge-base and
RAG_EMBEDDINGS=mistral.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# v2 (2026-12-06): guideline knowledge base built by rag_build_kb.py from rag_sources.json.
# v1 backups, unchanged: 'medical-knowledge-base-e5' (WHO merged PDF, Pinecone embeddings) and
# 'medical-knowledge-base' (same text, Mistral embeddings).
INDEX_NAME = os.environ.get("RAG_INDEX_NAME", "medical-knowledge-base-v2")
EMBEDDINGS = os.environ.get("RAG_EMBEDDINGS", "pinecone").lower()   # "pinecone" or "mistral"
PINECONE_EMBED_MODEL = "multilingual-e5-large"                       # 1024 dimensions
DIMENSION = 1024

# Shown in the report and given to the Evidence-Checker when no passages could be retrieved
RETRIEVAL_UNAVAILABLE = "GUIDELINE_RETRIEVAL_UNAVAILABLE"

# Passages below this cosine similarity are not given to the Evidence-Checker. multilingual-e5-large scores
# are compressed (unrelated text still scores about 0.80), so the value is calibrated on
# evaluation/rag_retrieval_eval.py results rather than chosen by intuition. Override with RAG_MIN_RELEVANCE.
# 0.855 on index v2 (2026-12-06, 34 test queries): 86% of kept passages on topic, 71 of 76 relevant passages
# kept, and the queries left empty are mostly topics the knowledge base does not cover (tortuous aorta, aortic
# calcification, 'No Finding'). Set RAG_MIN_RELEVANCE=0 when switching back to the v1 index.
MIN_RELEVANCE = float(os.environ.get("RAG_MIN_RELEVANCE", "0.855"))
NO_RELEVANT_PASSAGE = "No guideline passage was relevant enough"


def get_embeddings():
    """Embedding model for both documents and queries."""
    if EMBEDDINGS == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        return MistralAIEmbeddings(model="mistral-embed")
    from langchain_pinecone import PineconeEmbeddings
    return PineconeEmbeddings(model=PINECONE_EMBED_MODEL, pinecone_api_key=os.environ.get("PINECONE_API_KEY"))
