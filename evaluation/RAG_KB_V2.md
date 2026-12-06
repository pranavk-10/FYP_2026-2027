# Guideline knowledge base v2 (2026-12-06)

The Evidence-Checker's guideline search was rebuilt because the v1 knowledge base did not cover the model classes.

## Indexes (Pinecone, `multilingual-e5-large`, cosine)

| Index | Content | Status |
|---|---|---|
| `medical-knowledge-base-v2` | 1,845 passages from 16 documents + 28 StatPearls chapters (`multi_agent/rag_sources.json`) | **In use** (`rag_config.py`) |
| `medical-knowledge-base-e5` | v1: one merged WHO PDF (TB radiography, HEARTS, skin NTDs, childhood pneumonia, TB screening), 1,891 passages | Backup, unchanged |
| `medical-knowledge-base` | v1 text with Mistral embeddings | Backup, unchanged |

Switch back to v1: `RAG_INDEX_NAME=medical-knowledge-base-e5` and `RAG_MIN_RELEVANCE=0` in `.env`.

## Sources (v2)

| Model | Official guidelines / consensus | Reference texts |
|---|---|---|
| ECG | Fourth Universal Definition of MI (2018); AHA/ACCF/HRS ECG statements Parts III-VI (2009) | StatPearls: ECG fundamentals, STEMI, ST segment, T wave, LVH, RVH, LBBB, RBBB, AV blocks, chest pain/MI exclusion |
| X-ray | Fleischner glossary (2024); BTS pleural disease (2023); NICE NG12 1.1 lung; WHO TB radiography ch. 1-3 | StatPearls: cardiomegaly, effusion, pneumothorax, atelectasis, edema, COPD, IPF, hernias, nodule, pneumonia, pneumomediastinum |
| Skin | EADO melanoma guideline (2024); BAD BCC (2021); BAD actinic keratosis (2017); NICE NG12 1.7 skin | AAFP dermoscopy (2013); Frontiers review (2019); CCID case series (2021); StatPearls: dermatofibroma, cherry hemangioma, pyogenic granuloma, seborrheic keratosis, dysplastic nevus |

Not ingested: NICE NG106 heart failure (not downloaded). Build details: `multi_agent/rag_build_kb.py` (per-document page numbers, `[document | section]` header on each passage, reference/affiliation/copyright blocks removed, StatPearls treatment sections skipped).

## Retrieval check (`evaluation/rag_retrieval_eval.py`, 34 queries, top 3)

A passage counts as relevant when it mentions the query's finding (keyword rule, same for both indexes).

| | v1 (`-e5`) | v2 |
|---|---|---|
| Relevant passages in top 3, all queries | **7.8%** | **74.5%** |
| Top passage relevant | 14.7% | 79.4% |
| Queries with no relevant passage | 29 / 34 | 4 / 34 |
| ECG (6 queries) | 33% | 100% |
| X-ray (21 queries) | 3% | 62% |
| Skin (7 queries) | 0% | 90% |

Remaining X-ray gaps (no source covers them): pneumoperitoneum, tortuous aorta, aortic calcification, "No Finding". Lexical confusion remains for some queries (e.g. "Pneumonia" also retrieves pneumomediastinum text); a reranker would address this.

Relevance cut-off `MIN_RELEVANCE = 0.855`: keeps 71 of 76 relevant passages, 86% of kept passages are relevant, and the queries left empty are mainly the uncovered topics, which now produce "No guideline passage was relevant enough" instead of off-topic text.

## End-to-end run (ECG + X-ray + skin + CBC, `max_rounds=2`)

Result: `evaluation/results/e2e_multimodal_kb_v2.json`, HTTP 200 in 40 s, no rate-limit errors.

| | Before (v1, 2026-12-01) | After (v2) |
|---|---|---|
| ECG passage | WHO HEARTS p113 (CVD risk package) | Fourth Universal Definition of MI p. 20 + AHA Part III |
| X-ray passage | WHO TB radiography | StatPearls Cardiomegaly (evaluation, differential diagnosis) |
| Skin passage | WHO skin NTD guide (leprosy, Buruli ulcer) | AAFP dermoscopy (melanocytic nevus vs melanoma) |
| Evidence-Checker on MI | cited the one HEARTS page | cites the MI definition: ECG must be combined with biomarkers and serial ECG |
| Verdict | Myocardial Infarction 0.97 | Myocardial Infarction 0.978 (unchanged) |

Search queries are now one per finding (top 2 findings per model); a single combined query had let the conduction-disturbance passages take all ECG slots, leaving MI without a passage.

## Rate limits (checked 2026-12-06)

- Groq (`openai/gpt-oss-120b`, `gpt-oss-20b`): 8,000 tokens/min, 1,000 requests/day.
- Pinecone Starter: 5M embedding tokens/month per model (10M until 31 Dec 2026), 2,000 inference requests/min, ~507 tokens max per passage. Two full v2 builds used ~1.0M tokens.

## Limits

The passages explain what a model class means and how it is confirmed; they cannot confirm what is in the image. The keyword relevance rule is a proxy, not a clinical judgement.
