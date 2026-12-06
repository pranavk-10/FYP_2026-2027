# Pending Tasks

Last updated: 2026-12-06. Background and test results: `evaluation/DEBATE_PROTOCOL.md`,
`evaluation/TEST_RESULTS_2026-12-06.md`, `evaluation/RAG_KB_V2.md`.

---

## 🔴 High priority

### 1. No evidence that the debate adds value
- **Problem:** The CNNs, CBC reader and guideline search are each evaluated, but nothing shows that the four-agent
  debate gives better final answers than the CNN alone. This is the most likely viva and paper question.
- **Description:** The debate cannot see images, so it cannot fix a confident CNN error; its value is in handling
  uncertainty (referral flags, conflicting findings, open questions). That has to be measured, not assumed.
- **Solution:** Benchmark about 30 labelled cases (up to 100 per modality for the paper): CNN alone vs single LLM
  call vs full debate. Metrics: verdict accuracy, referral rate, dangerous misses (e.g. MI called normal), time,
  tokens. Ablations: no Skeptic, no RAG, 1 vs 2 rounds. Use the `debate_metrics` already in every verdict. Budget:
  10-12k tokens per 1-round case, 20-24k per 2-round case, about 200k tokens/day on Groq's free tier.
  File: new `evaluation/debate_benchmark.py`.

### 2. X-ray model fails silently
- **Problem:** The X-ray DenseNet121 has no calibration, no referral flag and no validation record. On unseen
  images it called all 4 pneumothoraces, a lobar pneumonia and other abnormal films "No Finding" (66-95%) without
  flagging them.
- **Description:** Because nothing flags these errors, the debate repeats them. The evidence sentences also read as
  if measured on the image ("exceeding normal cardiothoracic ratio"), and agents repeat them as observations.
- **Solution:** Add temperature calibration, per-class thresholds and an `abstain` referral flag like the ECG and
  skin models; document the training split and per-class AUROC; reword `CLINICAL_FINDINGS_MAP` to name the class
  only. File: `cnn_pipeline/xray/xray_inference.py`.

### 3. Skeptic misses the important challenge and overstates weak ones
- **Problem:** In a new test case the Skeptic rated MI at 39.7% as "Higher" likelihood than a conduction
  disturbance at 92.7%, and never asked whether melanoma (73.2%) should lead instead.
- **Description:** The Skeptic chooses its own challenges and rates its own likelihood, so the key question can be
  missed and weak challenges inflated.
- **Solution:** Build the candidate challenges in code before the Skeptic runs (ranking: two strong findings in
  different organ systems; mimic: two strong findings of the same multi-label model; referral flags; watch-list
  findings; grounding problems). The Skeptic argues each candidate and may add at most one of its own. Compute
  Higher / Similar / Lower in code from the probabilities. Optionally run the Skeptic on a different LLM.
  File: `multi_agent/nodes/skeptic.py`.

### 4. Quote check does not test relevance
- **Problem:** The system confirms a quote exists in the retrieved passages, not that it supports the claim.
  "Dermatoscopy should always be used" was quoted as support for "the lesion needs a biopsy".
- **Description:** A real but irrelevant quote currently counts as guideline support.
- **Solution:** Pair each quote with its claim (same table row), score relevance by key-term overlap plus e5
  embedding similarity, and label it Supports / Related / Irrelevant. Only "Supports" counts as guideline support
  for the Moderator; show the counts in the report. Set thresholds on about 40 hand-labelled quotes from saved
  transcripts. Optional later: a small-LLM judge for "Related" cases. File: `multi_agent/verification.py`.

---

## 🟡 Medium priority

### 5. Moderator rulings vary between runs
- **Problem:** The same case can get different rulings: the STEMI case went to round 2 in 2 of 5 runs.
- **Description:** Code rules limit the damage (multi-label rule, end rule, coverage rule), but the LLM's first
  ruling still varies. The "for the clinician" rule has only been tested offline.
- **Solution:** Run Samples 1-3 and the STEMI case about 10 times each, report verdict and ruling agreement in the
  paper, and confirm the clinician rule triggers live. Consider a more structured ruling if agreement is low.

### 6. Knowledge base gaps
- **Problem:** No relevant passage for pneumoperitoneum, aortic findings or "No Finding"; lexical confusions
  ("pneumonia" vs "pneumomediastinum"); NICE NG106 heart failure not ingested.
- **Description:** Retrieval is 74.5% relevant on 34 test queries; the misses are concentrated in these topics.
- **Solution:** Add NICE NG106 (`python multi_agent/rag_build_kb.py --only nice-ng106-heart-failure` after saving
  the PDF in `data/rag_sources/xray/`), a source for abdominal/aortic findings, and optionally a reranker.

---

## 🟢 Low priority

### 7. Production deployment
- **Problem:** The system runs only as a local prototype.
- **Description:** Not needed for the FYP; relevant if the project continues.
- **Solution:** Docker, separate TensorFlow (X-ray) and PyTorch (ECG, skin) services if RAM is limited,
  authentication, rate limiting and HTTPS.
