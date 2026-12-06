"""Retrieval check for the guideline knowledge base (Pinecone).

Runs a fixed set of search queries against one index and reports, for each query, the top-k passages,
their similarity scores and whether each passage is on topic. "On topic" is a transparent keyword
proxy: a passage counts as relevant when it mentions at least one of the query's topic terms.
It is not a clinical judgement, but it is the same rule for every index, so it shows the difference
between knowledge bases.

The queries are built the way the Evidence-Checker builds them (model labels + modality context),
one per model class, plus a few multi-label queries taken from real test runs.

Usage (from the repository root):
    python evaluation/rag_retrieval_eval.py --index medical-knowledge-base-e5
    python evaluation/rag_retrieval_eval.py --index medical-knowledge-base-v2 --k 3

Cost: one embedding call per query (about 15 tokens each), no LLM calls.
"""
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "multi_agent"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

from pinecone import Pinecone  # noqa: E402
from langchain_pinecone import PineconeVectorStore  # noqa: E402
from rag_config import get_embeddings  # noqa: E402

# (modality, query exactly as the pipeline would build it, topic terms that make a passage relevant)
QUERIES = [
    # ECG: 5 classes
    ("ecg", "Myocardial Infarction ECG diagnosis", ["myocardial infarction", "infarct", "troponin", "q wave"]),
    ("ecg", "ST/T-wave Changes ECG diagnosis", ["st segment", "st-segment", "t wave", "t-wave", "repolarization", "st depression", "st elevation"]),
    ("ecg", "Conduction Disturbance ECG diagnosis", ["bundle", "bbb", "fascicular", "conduction", "qrs duration", "av block", "atrioventricular block"]),
    ("ecg", "Ventricular Hypertrophy ECG diagnosis", ["hypertrophy", "lvh", "rvh", "voltage"]),
    ("ecg", "Normal ECG ECG diagnosis", ["normal ecg", "normal electrocardiogram", "normal limits", "normal qrs", "normal range"]),
    # X-ray: 20 labels
    ("xray", "Atelectasis chest X-ray", ["atelectasis", "collapse"]),
    ("xray", "Cardiomegaly chest X-ray", ["cardiomegaly", "cardiothoracic", "enlarged heart", "cardiac silhouette", "heart size"]),
    ("xray", "Lung Consolidation chest X-ray", ["consolidation"]),
    ("xray", "Pulmonary Edema chest X-ray", ["edema", "oedema"]),
    ("xray", "Pleural Effusion chest X-ray", ["effusion"]),
    ("xray", "Emphysema chest X-ray", ["emphysema", "hyperinflat", "copd"]),
    ("xray", "Pulmonary Fibrosis chest X-ray", ["fibrosis", "fibrotic", "reticular", "honeycomb"]),
    ("xray", "Diaphragmatic Hernia chest X-ray", ["hernia"]),
    ("xray", "Pulmonary Infiltration chest X-ray", ["infiltrat", "opacit"]),
    ("xray", "Lung Mass chest X-ray", ["mass", "lung cancer", "neoplas", "tumour", "tumor"]),
    ("xray", "Pulmonary Nodule chest X-ray", ["nodule"]),
    ("xray", "Pleural Thickening chest X-ray", ["pleural thickening", "thickened pleura", "pleural plaque"]),
    ("xray", "Pneumonia chest X-ray", ["pneumonia"]),
    ("xray", "Pneumothorax chest X-ray", ["pneumothorax"]),
    ("xray", "Pneumoperitoneum chest X-ray", ["pneumoperitoneum", "free air", "free intraperitoneal", "subdiaphragmatic"]),
    ("xray", "Pneumomediastinum chest X-ray", ["pneumomediastinum", "mediastinal air"]),
    ("xray", "Subcutaneous Emphysema chest X-ray", ["subcutaneous emphysema", "surgical emphysema", "subcutaneous air"]),
    ("xray", "Tortuous Aorta chest X-ray", ["tortuous", "aorta", "aortic"]),
    ("xray", "Aortic Calcification chest X-ray", ["calcif"]),
    ("xray", "No Finding chest X-ray", ["normal chest", "normal radiograph", "no abnormalit", "normal findings"]),
    # Skin: 7 classes
    ("skin", "Melanoma skin lesion", ["melanoma"]),
    ("skin", "Basal Cell Carcinoma skin lesion", ["basal cell", "bcc"]),
    ("skin", "Actinic Keratosis / Intraepithelial Carcinoma skin lesion", ["actinic", "bowen", "intraepithelial", "keratos"]),
    ("skin", "Benign Keratosis-like Lesion skin lesion", ["seborrh", "keratosis", "lentig", "lichen planus"]),
    ("skin", "Dermatofibroma skin lesion", ["dermatofibroma", "fibrous histiocytoma"]),
    ("skin", "Melanocytic Nevus skin lesion", ["nevus", "nevi", "naevus", "naevi", "mole"]),
    ("skin", "Vascular Lesion skin lesion", ["angioma", "hemangioma", "haemangioma", "pyogenic granuloma", "vascular lesion"]),
    # Multi-label queries from the 2026-12-01 test runs
    ("ecg", "Myocardial Infarction Conduction Disturbance Ventricular Hypertrophy ECG diagnosis",
     ["myocardial infarction", "infarct", "bundle", "conduction", "hypertrophy", "lvh"]),
    ("xray", "Cardiomegaly Pulmonary Edema Pleural Effusion chest X-ray",
     ["cardiomegaly", "cardiothoracic", "edema", "oedema", "effusion"]),
]


def is_relevant(text, terms):
    low = text.lower()
    return any(t in low for t in terms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default=None, help="JSON results file (default: evaluation/results/retrieval_<index>.json)")
    parser.add_argument("--pause", type=float, default=0.3, help="seconds between queries (rate-limit courtesy)")
    args = parser.parse_args()

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    store = PineconeVectorStore(index=pc.Index(args.index), embedding=get_embeddings())

    rows = []
    for modality, query, terms in QUERIES:
        hits = store.similarity_search_with_score(query, k=args.k, filter={"modality": modality})
        passages = []
        for doc, score in hits:
            m = doc.metadata
            passages.append({
                "score": round(float(score), 4),
                "relevant": is_relevant(doc.page_content, terms),
                "document": m.get("document_title"),
                "page": m.get("page_number"),
                "text": re.sub(r"\s+", " ", doc.page_content)[:220],
            })
        n_rel = sum(p["relevant"] for p in passages)
        rows.append({"modality": modality, "query": query, "precision_at_k": n_rel / args.k,
                     "top1_relevant": bool(passages and passages[0]["relevant"]),
                     "top1_score": passages[0]["score"] if passages else None, "passages": passages})
        top = passages[0] if passages else {}
        print(f"[{modality:4}] P@{args.k}={n_rel}/{args.k}  top1={top.get('score')}  "
              f"{query[:55]:55} -> {str(top.get('document'))[:45]} p{top.get('page')}")
        time.sleep(args.pause)

    summary = {}
    for mod in ("ecg", "xray", "skin", "all"):
        sel = [r for r in rows if mod == "all" or r["modality"] == mod]
        summary[mod] = {
            "queries": len(sel),
            "mean_precision_at_k": round(sum(r["precision_at_k"] for r in sel) / len(sel), 3),
            "top1_relevant_rate": round(sum(r["top1_relevant"] for r in sel) / len(sel), 3),
            "queries_with_no_relevant_passage": sum(1 for r in sel if r["precision_at_k"] == 0),
            "mean_top1_score": round(sum(r["top1_score"] or 0 for r in sel) / len(sel), 4),
        }
    print("\nSUMMARY", json.dumps(summary, indent=2))

    out = args.out or os.path.join(ROOT, "evaluation", "results", f"retrieval_{args.index}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"index": args.index, "k": args.k, "summary": summary, "queries": rows}, f, indent=2, ensure_ascii=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
