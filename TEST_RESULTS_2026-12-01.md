# Test Results: 2026-12-01 (skin model v2 integration)

Backend run locally (`uvicorn api:app`, CPU), inputs from `testing/`. Debate: `max_rounds=2`, `gradcam=true`.

| Component | Version |
|---|---|
| ECG | ConvNeXt-Tiny v3 (`ecg_convnext_v3_deploy.pth`) |
| X-ray | DenseNet121 (unchanged) |
| Skin | **ResNet18 v2** (`skin_v2_deploy.pth`, full HAM10000, test macro-AUROC 0.946) |
| Debate | `openai/gpt-oss-120b` (Groq), Moderator with 2048-token limit, retry and referral fallback |

## 1. `POST /api/predict/skin?gradcam=true` (`testing/skin.jpeg`)

- Primary: **Melanocytic Nevus 98.7%** (detected), all other classes unlikely (each under 0.5%).
- Malignancy score 0.4%, referral: no, overall risk: low.
- Grad-CAM heatmap returned (79 KB PNG); `model_info.version = skin-v2-resnet18`.
- Same answer on rotated (83%), flipped (98%) and cropped (98%) versions of the image.

## 2. `POST /api/analyze/multimodal` (ECG + X-ray + skin + CBC): HTTP 200 in 50 s

| Test | Result |
|---|---|
| ECG | Myocardial Infarction 97.8% (detected), conduction disturbance 63.7% (detected), hypertrophy 15.6% (watch-list); heatmap returned |
| X-ray | Cardiomegaly 72.0%; no heatmap (X-ray Grad-CAM not implemented) |
| Skin | Melanocytic Nevus 98.7%, malignancy score 0.4%, no referral; heatmap returned |
| CBC | Hemoglobin 15 g/dL, WBC 5,100/µL, platelets 350,000/µL: all normal |

**Verdict:** Myocardial Infarction, confidence 0.95 (below the ECG calibrated probability 0.978), action `finalize`.

**Secondary findings:**
- XRAY: Cardiomegaly (0.72) - obtain echocardiography for functional assessment
- ECG: Conduction Disturbance (0.637) - repeat ECG and consider electrophysiology review
- DERMOSCOPY: Melanocytic Nevus (0.987) - routine dermatology follow-up
- ECG: Ventricular Hypertrophy (0.156) - monitor with echo if clinically indicated

The skin summary given to the agents now includes the top-3 differential, the detected evidence line and the malignancy score. The Advocate treated the nevus as benign and unrelated to the cardiac finding, as intended.

**Observations**
- The Moderator recommended "reperfusion planning", which assumes an acute MI; the model cannot tell acute from old MI (the label itself was correctly not upgraded to "acute").
- Retrieved guideline passages for skin are still WHO skin-NTD documents (PENDING item 4).

## 3. Skin unit tests (`cnn_pipeline/skin/tests/test_research_pipeline.py`)

11 of 13 pass, including the new `test_v2_inference_schema` (output keys, tiers, malignancy score, referral line, heatmap). The 2 failing tests (`test_mapping_and_dataset`, `test_splits_disjoint_and_reproducible`) need the HAM10000 metadata and images in `cnn_pipeline/skin/data/`, which are not in the repository. Test-only packages: pandas, scikit-learn (not in the backend `venv`).

## 5. CBC flags and synthetic sample report (second run, same day)

`testing/cbc-report-format.pdf` is now a synthetic report ("Sample Patient", no real names). OCR + extraction read all 13 values and their printed reference ranges (platelets 1.5 - 4.1 lakhs/cumm converted to 150,000 - 410,000 /µL).

| Out of range | Value | Report range | Meaning passed to the agents |
|---|---|---|---|
| MCHC | 35.7 % | 31.5 - 34.5 | high: possible spherocytosis or sample artefact |
| Lymphocytes | 18 % | 20 - 40 | low: lymphopenia |
| Monocytes | 1 % | 2 - 10 | low: monocytopenia |

Neutrophils 79 % are within this report's range (40 - 80), so they are not flagged. The multimodal run (HTTP 200, 59 s) gave the same verdict (Myocardial Infarction, 0.97); the Advocate listed the three lab abnormalities as nonspecific and unrelated to the cardiac finding.

## 4. Frontend

`vite build` succeeds. The skin card shows the malignancy score, and the heatmap option now applies to ECG and dermoscopy.

## 6. Guideline retrieval (Pinecone embeddings)

All earlier runs today had **no guideline retrieval**: the Mistral embeddings API returned `402 Payment Required` and the Evidence-Checker silently fell back to "No retrieved evidence", then cited guidelines from memory (some with wrong years).

- New index `medical-knowledge-base-e5`: 1,891 / 1,891 passages, `multilingual-e5-large` (Pinecone Inference), built in 20 paced batches with no rate-limit errors. Old index `medical-knowledge-base` untouched (1,891 vectors).
- Multimodal run (HTTP 200, 47 s): 6 passages retrieved (ECG: WHO HEARTS p113, the MI definition; X-ray: TB documents p41, p229; skin: NTD guide p128, p157). Verdict unchanged (Myocardial Infarction, 0.97).
- Evidence-Checker cited only "[ECG | WHO HEARTS CVD Management Package, Page 113]" and marked the cardiomegaly claim "Not covered by retrieved guidelines".
- Failure test (index name pointed at a missing index): context marked `GUIDELINE_RETRIEVAL_UNAVAILABLE`, the Evidence-Checker named no guideline and wrote "None retrieved"; the frontend shows "no guideline passages retrieved".

## 7. Agent prompt fixes (3 full runs, compared with 3 earlier runs)

| Check | Earlier runs (3) | After fixes (3) |
|---|---|---|
| Treatment advice (reperfusion, anticoagulation) | 3 of 3 | 0 of 3 |
| Invented ratios ("0.65 x the MI probability") | 1 of 3 | 0 of 3 |
| Skeptic reply cut off mid-word | 1 of 3 (about 300 words each) | 0 of 3 (about 200 words) |
| Labs called "all normal" despite flags | 1 of 3 | 0 of 3 |
| Guideline citations | invented or none | retrieved pages only (WHO HEARTS p113; TB radiography p8) |
| Lab abnormality in the final secondary findings | 1 of 3 | 2 of 3 |

All runs HTTP 200; verdict Myocardial Infarction, confidence 0.97-0.978; 1 round each. Runs took 59-78 s (earlier single run 47 s); they were made back to back against the 8,000 tokens/min Groq limit.
Guideline searches now use each model's findings, e.g. ECG: "Myocardial Infarction Conduction Disturbance Ventricular Hypertrophy ECG diagnosis".
Remaining: the Skeptic still repeats the X-ray evidence wording ("enlarged cardiac silhouette ... PA"), see PENDING item 3; one run put the probability inside the verdict label ("Myocardial Infarction (97.8%)").
