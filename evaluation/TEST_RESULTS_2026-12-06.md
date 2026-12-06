# Test results 2026-12-06: unseen images and blood reports

Knowledge base: `medical-knowledge-base-v2` (see `RAG_KB_V2.md`). Debates: `openai/gpt-oss-120b` on Groq, `max_rounds=2`.
Raw outputs: `evaluation/results/web_images_cnn*.json`, `web_images_debates*.json`, `ocr_cbc_eval.json`.

## 1. CNNs on 50 images the models were not trained on

Sources: Wikimedia Commons (public domain / CC licences; ECGs from textbooks and ECGpedia, chest X-rays mostly from
one radiologist's teaching series) and the ISIC archive, BCN20000 collection (Hospital Clinic Barcelona, a
different hospital from HAM10000). Labels come from image captions or the archive's diagnosis field. This is
a robustness check on a small sample, not a validation.

| Model | Images | Primary label correct | Wrong but referred | Wrong, not referred |
|---|---|---|---|---|
| ECG | 16 | 9 | 1 | 6 |
| X-ray | 15 | 4 (+4 partly: right organ system, wrong label) | 0 (no referral logic) | 7 |
| Skin | 19 | 8 | 7 | 4 |

Main errors:
- **X-ray** called all 4 pneumothoraces, a COVID pneumonia, a lobar pneumonia, an effusion and a mesothelioma
  "No Finding" with 66-95% normality and no referral flag. The X-ray model has no calibration or referral rule.
- **ECG** is good on full 12-lead printouts (STEMI, RBBB, 2:1 AV block, LVH, hypokalaemia correct) and weak on
  other layouts (2-lead strips, small 3x4 prints). It called a new RBBB in suspected pulmonary embolism MI (96%)
  and a normal ECG hypertrophy (56%).
- **Skin**: one melanoma was called a nevus (72%, not referred), an actinic keratosis a nevus (83%), and two
  vascular lesions BCC / melanoma (false alarms). Seven of the eleven errors were referred by the model.

## 2. Full debates (9 cases)

| Case | CNN | Debate verdict | Comment |
|---|---|---|---|
| ECG anterior MI (small printout) | Hypertrophy 89% (wrong) | Ventricular Hypertrophy 0.89 | Repeats CNN error |
| X-ray pneumothorax | No Finding 73% (wrong) | No Finding 0.73 | Confident miss |
| Skin melanoma in situ | Benign keratosis 49%, referred | Refer to Specialist | Referral flag works |
| ECG LVH + X-ray cardiomegaly + skin angioma | LVH 93%, MI 87%; BCC 59% | Refer to Specialist (conflicting strong cardiac findings) | Sensible |
| ECG anterior STEMI (full 12-lead) | MI 97% (correct) | MI 0.96; cites MI definition and AHA Part III | Correct |
| ECG new RBBB, suspected PE | MI 96% (wrong) | MI 0.96 | Repeats CNN error |
| X-ray TB effusion | Effusion 63% (correct) | Refer to Specialist (below 0.70), ultrasound | Correct, cautious |
| Skin melanoma | Nevus 72% (wrong, not referred) | Melanocytic Nevus 0.72 | Confident miss |
| ECG LBBB (referred) + X-ray edema + skin BCC | ECG referral flag; BCC 93% | BCC 0.93 | ECG referral flag not carried into the verdict |

All 9 returned HTTP 200 (7-122 s), no Groq rate-limit errors, every guideline search found passages above the
0.855 cut-off, no treatment advice. The debate cannot see images, so it cannot correct a confident CNN error; it
works when the CNN signals uncertainty (referral flag, conflicting findings, probability below 0.70).

## 3. Demo samples (app: "Load sample: Sample 1 / 2 / 3")

Each sample has all four inputs. Files: `frontend/public/samples/sample1..3/`, sources and licences in
`frontend/public/samples/CREDITS.md`. Samples 2 and 3 use only images from outside the training sets (Wikimedia
Commons; ISIC BCN20000, not HAM10000). A Wikimedia nevus image uploaded by a HAM10000 author was replaced for
this reason. Each sample was run 2-3 times (API and browser); the verdict was identical every time.

| | Sample 1: cardiac | Sample 2: conduction + skin cancer | Sample 3: heart strain |
|---|---|---|---|
| ECG | MI 97.8%, conduction disturbance 63.7% | Conduction disturbance 99.3% (source: RBBB) | Hypertrophy 99.5%, ST/T changes 97.5% (source: LVH with repolarisation changes) |
| X-ray | Cardiomegaly 72.0% | No Finding 87.9% | No Finding 87.9% |
| Skin | Nevus 98.7% | BCC 93.5%, malignancy score 95.1% | Nevus 93.4% |
| CBC | High MCHC, low lymphocytes, low monocytes | High WBC 18,500, neutrophils 88%, low lymphocytes | High Hb 19.2, RBC 6.4, HCT 57%, eosinophils 9% |
| **Verdict** | **Myocardial Infarction, 0.97-0.98** | **Conduction Disturbance, 0.99** | **Ventricular Hypertrophy, 0.99** |
| Secondary | Cardiomegaly -> echo; conduction -> repeat ECG; nevus; labs -> repeat CBC | BCC -> biopsy; infection labs -> cultures/markers; X-ray normal | ST/T -> serial ECG; polycythemia -> EPO/repeat CBC; eosinophilia; nevus |
| Citations | MI definition p. 20, AHA Part III, StatPearls Cardiomegaly, AAFP | AHA Part III, StatPearls LVH, CCID BCC | AHA Part IV, StatPearls LVH, AAFP |

Changes made while preparing the demos:
- Normal X-ray: the guideline search used the model's lowest-probability labels (pneumonia, pneumothorax
  passages appeared for a normal film). It now searches the model's own result ("No Finding"), which scores
  below the relevance cut-off, so the report says no relevant passage was found.
- Moderator coverage rule (code): if out-of-range blood counts or a model referral flag are missing from the
  verdict, a line is added. The LLM had dropped the labs in 2 of 6 runs.
- Backup model (`multi_agent/llm.py`): Groq's free tier allows ~200,000 tokens/day for gpt-oss-120b and a
  four-input case uses ~25-30k, so ~6 full cases a day. After today's testing the daily limit was reached and
  the Moderator fell back to "Refer to Specialist, confidence 0". Each agent now retries on gpt-oss-20b (own
  limit) and the transcript says so. Verified: with the main model at its limit, Sample 1 still gave
  Myocardial Infarction 0.98, with "[Answered by backup model ...]" notes.

**Demo day:** avoid more than ~5 full rehearsal runs on the same day; with heatmaps on, a case takes 30-60 s
(longer when two cases are run back to back, because of the 8,000 tokens/min limit).

## 4. Blood-report reader on 6 synthetic CBC reports (`testing/make_cbc_test_set.py`)

Iron-deficiency anaemia (PDF), bacterial infection (PNG, x10^3/uL), thrombocytopenia in SI units without printed
ranges (PDF), macrocytic anaemia as a phone photo (JPEG), polycythemia (PNG), normal (JPEG). 78 values, 22 abnormal.

| | Before fixes | After fixes |
|---|---|---|
| Values correct | 69/78 (88.5%) | **78/78** |
| Flags correct | 71/78 (91.0%) | **78/78** |
| Abnormal values caught | 19/22 | **22/22** |
| False abnormal flags | 1 | 0 |

Causes found and fixed (`ocr_pipeline/`):
1. Tesseract read scanned tables column by column, so values drifted onto other tests -> row mode (`--psm 6`).
2. Decimal points lost on low-resolution/blurred images ("31.5" -> "315") -> greyscale, upscale to 2,400 px, contrast stretch.
3. "18.5 x10^3/uL" not converted -> unit rules for x10^3/uL, x10^9/L, g/L, L/L in the extraction prompt.
4. Unreadable platelet value filled from the range column -> prompt rule: unreadable = null, never use the range column.
5. Scanned (image-only) PDFs returned no text: PDFs used pdf2image, which needs Poppler (not installed), then a
   text-layer fallback -> PyMuPDF: text layer when present, otherwise OCR of the page at 300 DPI.
6. Safety net: values outside physiological bounds are marked `unverified` (not flagged) and passed to the agents
   as "check the original report"; printed ranges far from the adult range are ignored. In a scanned-PDF test the
   guard caught a real misreading (haematocrit "315 %").
