# Pending Tasks

Last updated: 2026-12-01. Test status: `TEST_RESULTS_2026-12-01.md` (skin v2 integration, 4-test case passing).
ECG model details: `ecg_updated/docs/ECG_V3_PLAN.md` and `cnn_pipeline/ecg/notebooks/README.md`.

---

## 🔴 High priority

### 1. Commit the current work (repository hygiene)
- Done 2026-12-01: `stuff/`, `scratch/` and `ecg_updated/deploy/weights/` are in `.gitignore`.
- Remove `cnn_pipeline/skin/weights/model_ham10000_v2.pth` (134 MB training checkpoint) from the repo; inference needs only `skin_v2_deploy.pth`.
- Removed `model_ham10000_upgraded.pth` (old skin v1, 129 MB) on 2026-12-01. Still unused: `model_ham10000_best.pth` (kept for the skin research tests) and `cnn_pipeline/ecg/weights/model_ecg_image_best.pth` (ECG v1 rollback only).
- The old sample CBC report showed a real-looking patient name; it is replaced by a synthetic report (`testing/make_sample_cbc.py`). The old file is still in Git history.

### 2. Evaluate the debate itself (needed for the paper)
- The CNNs are evaluated; the multi-agent debate is not. Nothing yet shows it adds value over the CNN alone.
- Benchmark on ~100 labelled cases per modality (ECG: PTB-XL fold 10 images + Mendeley printouts):
  **CNN alone** vs **single LLM call** vs **full debate**.
- Metrics: accuracy of the final verdict, referral rate, dangerous misses (e.g. MI called normal), time and API calls per case.
- Ablations: no Skeptic, no RAG, 1 vs 2 rounds.
- **Files**: new script, e.g. `evaluation/debate_benchmark.py`; uses `multi_agent/graph.py`.

---

## 🟡 Medium priority

### 3. X-ray model: validation record and evidence wording
- Document how the DenseNet121 was trained and tested (dataset split, per-class AUROC). No validation numbers exist in the repo.
- Explain why `testing/xray.jpeg` changed from "No Finding" (2026-10-08) to "Cardiomegaly 72%" (2026-11-01).
- Reword `CLINICAL_FINDINGS_MAP` so it names the class only. Example: "Enlarged cardiac silhouette exceeding normal cardiothoracic ratio on PA view" is repeated by the agents as if it were measured on the image.
- **Files**: `cnn_pipeline/xray/xray_inference.py` (line ~66)

### 4. RAG knowledge base matching the model classes
- Current documents: ECG → WHO HEARTS (hypertension/CVD risk), skin → WHO skin NTDs (leprosy, Buruli ulcer). Neither covers the CNN classes.
- Skin v2 now outputs tiers and referrals, so the dermoscopy retrieval documents are the main remaining skin gap.
- Add: Fourth Universal Definition of MI and a standard ECG interpretation reference (conduction blocks, hypertrophy criteria); dermoscopy/melanoma guidance (ABCD rule, 7-point checklist). Check licences before ingesting.
- Retrieval works again (Pinecone embeddings), but the X-ray and skin passages are still TB / skin-NTD text; new documents need re-running `rag_setup.py --rebuild`.
- **Files**: `multi_agent/rag_setup.py`, `multi_agent/nodes/evidence.py`

### 5. Debate improvements still open
- Use a different LLM for the Skeptic (all four roles currently use `openai/gpt-oss-120b`).
- Save each debate transcript (input, turns, verdict, model names, timestamp) as JSON for the audit trail and the paper.
- Optional patient context in the API (age, sex, main symptom).
- Structured outputs for Advocate / Skeptic / Evidence (formatting still drifts between runs).
- **Files**: `multi_agent/nodes/*.py`, `backend/api.py`

### 6. Grad-CAM for X-ray
- ECG and skin heatmaps work (`?gradcam=true` on the predict endpoints, `gradcam` form field on analyze endpoints).
- X-ray: TensorFlow Grad-CAM on DenseNet121 `conv5_block16`.
- The frontend already shows an "Attention heatmap" toggle when `explainability.heatmap_png_base64` is present.

### 7. API polish
- Add a lightweight `/health` endpoint that reports whether each model loaded.
- Standardise error responses across single and multimodal endpoints.
- **Files**: `backend/api.py`

---

## 🟢 Low priority

### 8. ECG model extensions (paper extras)
- Robustness test: AUROC vs extra blur, rotation, JPEG compression and low resolution.
- Subgroup check: AUROC by sex and age group (saved logits on Drive, no GPU needed).
- Two more training seeds for stage 2 (mean ± SD).
- Rhythm classes (atrial fibrillation, tachycardia, bradycardia) from PTB-XL rhythm statements.
- Second real-paper test set: ECG-Image-Database (PhysioNet), fold-10 records only.

### 9. Production deployment
- Docker containerisation.
- Separate TensorFlow (X-ray) and PyTorch (ECG, skin) services if RAM is limited.
- Authentication, rate limiting and HTTPS.

---

## ✅ Completed

**ECG**
- [x] **ECG model v3**: ConvNeXt-Tiny, 5 PTB-XL superclasses, multi-label, trained on GenECG images with patient-level folds. Test macro-AUROC 0.931 (clean) / 0.917 (photo); MI vs normal on real Mendeley printouts 0.947. `cnn_pipeline/ecg/`
- [x] ECG calibration (temperature 1.38), per-class thresholds, risk tiers, normality score, referral flag (`abstain`)
- [x] ECG Grad-CAM heatmap (opt-in)
- [x] Mendeley leakage audit (928 files → 491 unique)
- [x] Old inference files moved out of the code folders (local copies in `stuff/old_inference/`). ECG v1 rollback from Git history: `git show 036e7e6:cnn_pipeline/ecg/ecg_inference.py > cnn_pipeline/ecg/ecg_inference.py` (v1 weights `model_ecg_image_best.pth` are still in the repo)
- [x] ECG notebooks organised in `cnn_pipeline/ecg/notebooks/` with a cell-by-cell README

**Other models and services**
- [x] X-ray CNN pipeline (DenseNet121, TensorFlow), Keras version mismatch fix — `cnn_pipeline/xray/`
- [x] Skin CNN pipeline (ResNet18, HAM10000) with research tooling — `cnn_pipeline/skin/`
- [x] **Skin model v2** (Pranav, 2026-11-04): ResNet18 on the full HAM10000 with a lesion-level split (7,019 / 1,499 / 1,497). Test accuracy 0.782, macro-F1 0.678, macro-AUROC 0.946; temperature 1.69 (ECE 0.096 → 0.019). Deploy file `skin_v2_deploy.pth`
- [x] Skin output parity with ECG: per-class thresholds, detected / watch-list / unlikely tiers, malignancy score, melanoma/BCC/AKIEC watch-list, referral flag, class-level evidence lines
- [x] Skin Grad-CAM wired into the API (`gradcam` flag on all skin endpoints) and shown in the frontend with the malignancy score
- [x] Blood report OCR: Tesseract + Groq JSON schema + reference-range flags — `ocr_pipeline/`
- [x] All 13 CBC values flagged low / normal / high, using the reference range printed on the report (extracted and unit-converted) or a standard adult range (sex-specific for Hb, RBC, HCT); out-of-range values with their meaning go to the agents and the frontend (new Reference column)
- [x] Sample CBC report replaced with a synthetic one (no real names); generator `testing/make_sample_cbc.py`
- [x] **Guideline retrieval moved off Mistral** (the Mistral key returned 402 Payment Required, so retrieval had silently failed): new index `medical-knowledge-base-e5` (1,891 passages) embedded with Pinecone Inference `multilingual-e5-large`, so only `PINECONE_API_KEY` is needed. Settings in `multi_agent/rag_config.py`; the old Mistral index `medical-knowledge-base` is kept unchanged (switch back with `RAG_INDEX_NAME` / `RAG_EMBEDDINGS=mistral` in `.env`). `rag_setup.py` paces uploads under the 250k tokens/min limit and will not clear a filled index without `--rebuild`
- [x] Evidence-Checker cites only retrieved passages; when retrieval fails it names no guidelines and says so, and the report shows "no guideline passages retrieved"
- [x] Agent prompt fixes: diagnostic next steps only, never treatment (rule in `GROUNDING_RULE` plus a Moderator code check that flags treatment terms); Skeptic uses Higher / Similar / Lower instead of invented ratios, bases alternatives on reported findings and stays under 200 words; Advocate gives one finding per bullet and counts out-of-range labs; `reasoning_effort="low"` on all four agents
- [x] Guideline search queries built from each model's own findings (per modality); the old `llama-3.1-8b-instant` query helper had been removed by Groq and was silently failing
- [x] FastAPI backend: predict and analyze endpoints for ECG, X-ray, skin; multimodal endpoint with blood report — `backend/api.py`
- [x] `requirements.txt` includes `timm` and `scipy`

**Debate engine** — `multi_agent/`
- [x] LangGraph debate (Advocate → Skeptic → Evidence-Checker → Moderator) with RAG over WHO guidelines in Pinecone
- [x] Hard round limit: the debate always ends at `max_rounds`; no consensus → "Refer to Specialist / Inconclusive"
- [x] Grounding rule in every agent: no image features stated as observed, no labels more specific than the model (e.g. no "acute" MI)
- [x] Summary shows top-3 differential and model referral flags for every modality
- [x] Moderator notes passed to the next round
- [x] Per-modality guideline retrieval for multimodal cases
- [x] Per-modality assessment with `secondary_findings` in the verdict (X-ray and skin findings no longer dropped when an ECG is present)
- [x] Confidence capped at the model's calibrated probability; consistent verdicts for the same ECG across combinations
- [x] Token and rate-limit optimisation, search-query extraction with `llama-3.1-8b-instant`
- [x] Moderator output limits (2048 tokens, short audit trail, at most 4 secondary findings), one retry on invalid JSON and a referral fallback instead of a 500 error

**Frontend** — `frontend/`
- [x] React + Vite clinical-report interface: case inputs with drag-and-drop, conclusion first, results by test, collapsible panel discussion (markdown), guideline passages with sources, print layout, honest progress timer
- [x] Backend address configurable with `VITE_API_URL` (`frontend/.env.example`)
