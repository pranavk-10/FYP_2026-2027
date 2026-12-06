# v1 builder: ingests the merged WHO PDF (data/RAG_WHO.pdf) into 'medical-knowledge-base-e5', which is kept as a
# backup. The current knowledge base (v2) is built by rag_build_kb.py from rag_sources.json.
## isko setup karna baki hai

# import os
# import time
# from pinecone import Pinecone, ServerlessSpec
# from langchain_pinecone import PineconeVectorStore
# from langchain_mistralai import MistralAIEmbeddings
# from langchain_core.documents import Document
# from dotenv import load_dotenv

# load_dotenv()

# pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
# index_name = "medical-knowledge-base"

# if index_name not in pc.list_indexes().names():
#     print(f"Creating Pinecone index: {index_name}...")
#     pc.create_index(
#         name=index_name,
#         dimension=1024,
#         metric="cosine",
#         spec=ServerlessSpec(cloud="aws", region="us-east-1")
#     )
#     while not pc.describe_index(index_name).status['ready']:
#         time.sleep(1)

# index = pc.Index(index_name)
# embeddings = MistralAIEmbeddings(model="mistral-embed")

# sample_docs = [
#     Document(
#         page_content="Clinical Guidelines for Pneumonia: Radiographic evaluation typically reveals lobar consolidation or patchy opacities. A right lower lobe opacity is highly indicative of pneumonia when accompanied by clinical symptoms.",
#         metadata={"source": "WHO_Guidelines_Pneumonia"}
#     ),
#     Document(
#         page_content="Cardiomegaly Imaging: An enlarged cardiac silhouette on a chest X-ray suggests cardiomegaly. While it can be associated with pulmonary edema, isolated cardiomegaly without pleural effusion or vascular congestion is less indicative of acute heart failure.",
#         metadata={"source": "Radiology_Reference"}
#     )
# ]

# print("Uploading documents to Pinecone...")
# vector_store = PineconeVectorStore(index=index, embedding=embeddings)
# vector_store.add_documents(sample_docs)
# print("Ingestion complete. The Evidence-Checker can now retrieve facts.")

# =====================================================================
# PRODUCTION WHO GUIDELINES PDF INGESTION PIPELINE (PRIORITIES 1 & 3)
# =====================================================================

import os
import sys
import time
import argparse
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_config import INDEX_NAME, DIMENSION, EMBEDDINGS, get_embeddings

load_dotenv()

# Pinecone Inference (Starter plan) allows 250,000 passage tokens per minute; stay well below it.
TOKENS_PER_MINUTE_BUDGET = 150_000
CHARS_PER_TOKEN = 3.5   # rough estimate for English text


def get_pdf_path():
    """Returns absolute path to the WHO guidelines PDF file."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(base_dir, "data", "RAG_WHO.pdf")
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"WHO Guidelines PDF not found at: {pdf_path}")
    return pdf_path


def determine_modality_and_doc(page_num_1indexed):
    """
    Maps 1-indexed page numbers from the merged WHO PDF to target modality and document.
    - Pages 1-44: Chest Radiography in TB Detection (X-Ray)
    - Pages 45-124: HEARTS CVD Risk Management (ECG)
    - Pages 125-181: Recognizing Skin NTDs (Skin)
    - Pages 182-215: Childhood Pneumonia Guidelines (X-Ray)
    - Pages 216-283: WHO Consolidated TB Screening Guidelines (X-Ray)
    """
    p = page_num_1indexed
    if 1 <= p <= 44:
        return "xray", "WHO Chest Radiography in TB Detection"
    elif 45 <= p <= 124:
        return "ecg", "WHO HEARTS CVD Management Package"
    elif 125 <= p <= 181:
        return "skin", "WHO Recognizing Skin NTDs Guide"
    elif 182 <= p <= 215:
        return "xray", "WHO Childhood Pneumonia Classification"
    else:
        return "xray", "WHO Consolidated TB Screening Guidelines"


def _add_with_retry(vector_store, batch, ids, attempts=5):
    """Uploads one batch; waits and retries when Pinecone returns a rate-limit error."""
    for attempt in range(attempts):
        try:
            vector_store.add_documents(batch, ids=ids)
            return
        except Exception as e:
            if attempt == attempts - 1 or "429" not in str(e) and "rate" not in str(e).lower():
                raise
            wait = 20 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s and retrying...")
            time.sleep(wait)


def setup_rag_pipeline(pdf_path=None, index_name=INDEX_NAME, batch_size=96, rebuild=False):
    """
    Loads the WHO guidelines PDF, tags every page with its modality, splits it into 500-character
    passages, embeds them (see rag_config.py) and uploads them to the Pinecone index.
    An existing index that already holds vectors is only cleared when rebuild=True.
    """
    if not os.environ.get("PINECONE_API_KEY"):
        raise ValueError("PINECONE_API_KEY is missing from environment / .env file.")
    if EMBEDDINGS == "mistral" and not os.environ.get("MISTRAL_API_KEY"):
        raise ValueError("RAG_EMBEDDINGS=mistral needs MISTRAL_API_KEY in .env.")

    if pdf_path is None:
        pdf_path = get_pdf_path()

    print("=== WHO guideline knowledge base setup ===")
    print(f"Index: {index_name} | embeddings: {EMBEDDINGS}")
    print(f"Loading PDF from: {pdf_path}")

    # 1. Load PDF pages with modality metadata
    loader = PyPDFLoader(pdf_path)
    raw_docs = []
    for idx, doc in enumerate(loader.lazy_load()):
        page_num = idx + 1
        modality, doc_title = determine_modality_and_doc(page_num)
        doc.metadata["page_number"] = page_num
        doc.metadata["modality"] = modality
        doc.metadata["document_title"] = doc_title
        raw_docs.append(doc)
    print(f"Loaded {len(raw_docs)} pages.")

    # 2. Split into 500-character passages
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    chunks = splitter.split_documents(raw_docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    print(f"Split into {len(chunks)} passages.")

    # 3. Create the index, or check that an existing one may be overwritten
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if index_name not in [idx.name for idx in pc.list_indexes()]:
        print(f"Creating index '{index_name}' (dimension {DIMENSION}, cosine)...")
        pc.create_index(name=index_name, dimension=DIMENSION, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
    else:
        count = pc.Index(index_name).describe_index_stats().get("total_vector_count", 0)
        if count and not rebuild:
            raise SystemExit(f"Index '{index_name}' already holds {count} vectors. "
                             "Run with --rebuild to clear and re-upload it.")
        if count:
            print(f"Clearing {count} existing vectors (--rebuild)...")
            pc.Index(index_name).delete(delete_all=True)

    vector_store = PineconeVectorStore(index=pc.Index(index_name), embedding=get_embeddings())

    # 4. Upload in batches, paced to stay under the embedding tokens-per-minute limit
    total = len(chunks)
    n_batches = (total + batch_size - 1) // batch_size
    for b, i in enumerate(range(0, total, batch_size), start=1):
        batch = chunks[i:i + batch_size]
        ids = [f"who-p{c.metadata['page_number']}-c{c.metadata['chunk_id']}" for c in batch]
        started = time.time()
        _add_with_retry(vector_store, batch, ids)
        tokens = sum(len(c.page_content) for c in batch) / CHARS_PER_TOKEN
        min_seconds = 60 * tokens / TOKENS_PER_MINUTE_BUDGET
        print(f"Batch {b}/{n_batches} uploaded (~{int(tokens):,} tokens)")
        time.sleep(max(0.0, min_seconds - (time.time() - started)))

    time.sleep(5)
    final = pc.Index(index_name).describe_index_stats().get("total_vector_count", 0)
    print(f"\nDone. Index '{index_name}' now holds {final} vectors (expected {total}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the guideline knowledge base in Pinecone.")
    parser.add_argument("--index", default=INDEX_NAME, help=f"index name (default: {INDEX_NAME})")
    parser.add_argument("--rebuild", action="store_true", help="clear and re-upload an index that already has vectors")
    args = parser.parse_args()
    setup_rag_pipeline(index_name=args.index, rebuild=args.rebuild)
