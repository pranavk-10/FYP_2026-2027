# Debate protocol v2: challenge rulings, focused second round, quote check

Code: `multi_agent/nodes/moderator.py`, `skeptic.py`, `advocate.py`, `evidence.py`, `multi_agent/verification.py`.
UI: "How the panel decided" section of the report (`frontend/src/components/DebateRecord.jsx`).

## Why it changed

In the first version the agents talked, but the debate did little work: about 90% of cases ended after one round,
the Skeptic's challenges were never answered one by one, the Moderator could ask for a second round without saying
what it should settle, and nothing checked that guideline quotes were real. Version 2 turns the debate into a
protocol in which every challenge gets a recorded ruling and the rules that decide the outcome run in code.

## The protocol

| Step | Who | What | Enforced by |
|---|---|---|---|
| 1 | Advocate | Proposes the lead diagnosis from the model outputs | prompt |
| 2 | Skeptic | Raises at most 4 numbered challenges (C1, C2, ...), each tied to a reported finding | prompt |
| 3 | Evidence-Checker | Checks the 3 most decisive claims against retrieved guideline passages | prompt |
| 3a | System | Every quote is compared with the retrieved passages, every citation with the retrieved sources | code (`verification.py`) |
| 4 | Moderator | Rules on **every** challenge: accepted, rejected or open | prompt + schema (`ChallengeRuling`) |
| 4a | System | An "open" challenge not backed by a reported finding is rejected | code |
| 4b | System | Round 2 is held only if a challenge is open; at most 2 are carried, lead-diagnosis questions first | code |
| 5 | Round 2 | Advocate answers only the open questions; Skeptic says Resolved / Still open; no new challenges; Evidence-Checker searches the guidelines for those questions | prompts + code (new IDs ignored and counted) |
| 6 | System | End of the last round: an open question about the lead diagnosis turns the case into "Refer to Specialist / Inconclusive" with the question stated; other open questions are listed for the clinician | code |

**"Backed" means:** the challenge's `based_on` names a model finding in the detected or watch-list tier or with
calibrated probability of at least 0.40, a modality's referral flag, or an out-of-range blood count.

**Round limit:** 2 by default (1-3 in the UI). The limit is a hard stop in `graph.route_debate` and in the
Moderator, so the debate cannot loop whatever the LLM answers. More questions never mean more rounds: they are
either resolved, turned into a referral, or passed to the clinician.

**Why 2 rounds and 2 questions:** each extra round costs about 8-12k tokens on Groq's free tier (about 200k
tokens/day), most debate value comes in the first 1-2 rounds, and if two rounds of evidence cannot settle a doubt
about the lead diagnosis, referral is the clinically correct outcome.

## Quote and citation check

The Evidence-Checker is told to quote only word for word from the retrieved passages. The system then classifies
every quote outside the Claim column:

| Class | Rule | Effect |
|---|---|---|
| verified | the quote's words appear in a retrieved passage (>= 80% of word trigrams, ignoring case, punctuation and hyphens) | normal |
| paraphrased | not word for word, but >= 80% of its content words are in one passage | reported |
| from the debate | the words come from an agent's turn, not from a guideline | not counted as guideline text |
| not found | none of the above | reported; the Moderator is told to give it no weight |

A citation matches when most of its identifying words (author, title words, year) appear in one retrieved source
label and its page number, if any, is that label's page. Tested on saved transcripts: the real citations all
matched, and an invented citation and a real citation with a wrong page were both caught.

## Live test results (2026-12-06, gpt-oss-120b, raw output: `evaluation/results/debate_v2_tests.json`)

- Samples 1-3: 1 round each, the same verdicts as before (MI 0.97, Conduction Disturbance 0.99, Ventricular
  Hypertrophy 0.99), about 10-12k tokens per case, every challenge ruled with a reason.
- ECG STEMI (MI 96.7% + conduction disturbance 80.4%) + referred skin lesion: in one run C1 ("conduction
  disturbance could mimic MI") was carried to round 2. The Advocate answered only C1, the Skeptic replied
  "Still open", and the guideline search targeted that question. It stayed open, so the system referred the case
  with the question stated (21k tokens). In a second run the Moderator rejected C1 in round 1. LLM rulings vary
  between runs; the rules applied to the rulings do not.
- Problem found and fixed: the Moderator carried speculative links between findings ("eosinophilic myocarditis",
  "sepsis causing conduction problems") into round 2, which cannot settle them. These now go straight to
  "Open questions for the clinician" (rule `_debatable` in moderator.py).
- Quote check over 12 runs: 44 of 49 quotes were word for word, 4 paraphrased and 1 not found (LBBB case).
  Citations: one false alarm (an explanation attached after the citation) was fixed; one Sample 3 run showed
  2 of 4 citations matched, which has not been re-checked yet.
- Groq per-minute limit: on a 429 per-minute error the main model now waits and retries once (at most 30 s)
  before falling back to the backup model.

## Check runs and fixes (2026-12-06, second session, new Groq key)

| Run | Rounds | Challenges (ruled) | Verdict | Quotes | Citations | Tokens |
|---|---|---|---|---|---|---|
| Sample 1 (app) | 1 | 3 (3) | Myocardial Infarction 0.97 | 1/1 | 7/7 | 11.2k |
| Sample 2 (app) | 1 | 3 (3) | Conduction Disturbance 0.99 | 3/3 | 3/3 | 10.9k |
| Sample 3 (app) | 1 | 3 (3) | Ventricular Hypertrophy 0.99 | 2/2 | 1/1 | 11.6k |
| STEMI + referred skin, run A | 1 | 3 (3) | Myocardial Infarction 0.96 | 2/2 | 4/4 | 10.3k |
| STEMI + referred skin, run B | 1 | 4 (3) | Myocardial Infarction 0.96 | 4/4 | 3/3 | 10.3k |
| STEMI + referred skin, after fixes | 2 | 3 (3) | Myocardial Infarction 0.96 + open question C1 | 2/2 | 3/3 | 19.8k |
| Sample 3 (script, after fixes) | 1 | 3 (3) | Ventricular Hypertrophy 0.99 | 4/4 | 2/2 | 11.0k |

The report layout was checked in the app (screenshots of Sample 1: conclusion, "How the panel decided" with the six
numbers and a ruling badge per challenge). Fixes made from these runs:

1. **Citation matcher false alarms.** A source cell listing two sources ("• StatPearls <br>• Rautaharju et al") was
   checked as one citation, and sentences such as "No passage in context addresses ..." were treated as citations.
   Each listed source is now checked separately and explanatory text is skipped. On all saved runs: 54/54
   citations match; invented citations and wrong page numbers are still caught.
2. **Verdict text.** "Conduction Disturbance 99.2%" -> "Conduction Disturbance" (bare percentages are removed, as
   were '(0.96)' and 'ECG:' before).
3. **Strong findings dropped from the verdict.** Sample 3 once left out ST/T-wave changes (97.5%). The coverage
   rule now adds every detected or >= 0.70 image-model finding that the verdict does not mention.
4. **Multi-label rule enforced in code.** In 3 of 4 STEMI runs the Moderator rejected "conduction disturbance may
   mimic MI" with "MI 96.7% vs CD 80.4%", although the prompt says the ECG model is multi-label (independent
   sigmoid outputs; only the skin model uses softmax). A rejection that only compares probabilities, when the
   alternative is a strong (>= 0.70) finding of the same multi-label model as the lead, is now re-opened by the
   system (`_probability_only_rejection`). Rejections with a real ground ("both reported and can coexist") are
   kept. Checked on the two real faulty reasons and four controls (Sample 1 with CD 63.7%, a weak alternative,
   a valid rejection, the skin model): 6/6 correct.
5. **Unruled challenges.** The Moderator is now given the exact list of the Skeptic's IDs (e.g. "exactly 4: C1,
   C2, C3, C4, including any bullet after the table"). After this change 2 of 2 runs ruled every challenge.

In the run after the fixes the STEMI case went to round 2 on C1 ("conduction disturbance may be primary rather
than secondary to MI"); the Advocate answered only C1, the Skeptic replied "Still open", and the Evidence-Checker
found no guideline that settles it. Because the question does not change the lead diagnosis, the verdict stayed
Myocardial Infarction 0.96 and C1 is listed under "Open questions for the clinician".

## What is recorded per case (`final_verdict.debate_metrics`, `challenge_log`, `open_questions`)

rounds used, challenges raised, accepted, rejected (and how many by the system rule), carried to round 2,
resolved in round 2, unresolved at the end, new challenges ignored, whether the verdict changed after round 1,
quotes checked / verified / paraphrased / not found, citations checked / matched, LLM calls, backup-model calls and
tokens used. `challenge_log` lists every challenge with its ruling, reason, the finding it rests on and the round
it was decided in.

## Version 3 (2026-12-06, third session): challenges built in code, quote relevance

Code: `multi_agent/challenges.py` (new), `nodes/skeptic.py`, `nodes/moderator.py`, `nodes/advocate.py`,
`verification.py`. Raw output: `evaluation/results/debate_v3_tests.json`.

### 1. The system chooses the Skeptic's challenges

**Problem.** The Skeptic chose its own challenges and rated their likelihood itself. On the random case it rated
an MI at 39.7% "Higher" than the 92.7% lead and never asked whether a melanoma at 73.2% should lead.

**Now.** Before the Skeptic runs, `challenges.py` reads the model outputs and the Advocate's lead (the Advocate
ends with a `Lead diagnosis:` line) and builds up to 4 challenges, in this priority order:

| Type | When | Concerns the lead? | If left open |
|---|---|---|---|
| Referral flag | a model raised its referral flag | yes, if it is the lead's model | normal rules |
| Mimic | another detected or >= 0.70 output of the same multi-label model (ECG, X-ray), with the known reason one can mimic or mask the other | only if the alternative is >= 0.70 | strong: round 2; moderate: passed to the clinician |
| Ranking | a strong (>= 0.70), non-benign finding in a different organ system | yes | passed to the clinician (an urgency judgement) |
| Grounding | the Advocate stated image features the models do not output, called the MI acute, or named a treatment | no | accepted (wording gets no weight) |
| Watch-list | a finding in the model's watch-list tier (at most 2) | no | passed to the clinician (settled by a test) |

"Likelihood vs lead" is computed in code from the calibrated probabilities (Higher / Similar / Lower, 10-point
margin), e.g. "Lower (39.7% vs lead 92.7%)". The Skeptic LLM argues each challenge in one line (it may say "Weak:")
and may add one of its own, which must rest on a reported finding (two if the system found nothing). The system
writes the Skeptic's table. For system challenges, the Moderator's ruling is combined with the type, the finding
and the lead flag set in code; rulings on IDs the Skeptic never raised are ignored.

### 2. Quote relevance

**Problem.** The quote check confirmed that a quote exists in the retrieved passages, not that it supports the claim:
"Dermatoscopy should always be used in the clinical assessment of skin tumors" counted as support for "the lesion
is a melanoma and warrants biopsy".

**Now.** Every real quote (verified or paraphrased) is paired with its claim (same table row) and labelled:

| Label | Rule (`verification.relevance_label`) | Effect |
|---|---|---|
| direct | claim only states a model result: the quote names the method (ECG, radiograph, dermoscopy, QRS/leads); claim links two conditions: the quote names the same two; other claims: the quote contains >= 20% of the claim's key terms | counts as guideline support |
| related | same topic but does not address the claim, or a document title | background only; the Moderator is told it does not make a claim "Supported" |
| irrelevant | the quote names only other conditions than the claim | no weight |

**Evaluation** (`evaluation/quote_relevance_eval.py`, labels in `evaluation/quote_relevance_labels.json`, labelled
by the team with Claude, not by a clinician):

| Test | Pairs | 3-class accuracy | Direct vs not | Precision of "direct" |
|---|---|---|---|---|
| Real pairs from saved debates, leave-one-out | 84 | 88.1% | 91.7% | 100% |
| Constructed mismatches (claim and quote about different conditions) | 20 | 100% | 100% | - |
| Fresh pairs from today's live runs, labelled before scoring | 20 | 95% | 95% | 100% |
| Baseline: e5 embedding similarity alone (leave-one-out) | 104 | - | 72.1% (majority class 54.8%, AUROC 0.775) | - |

Every error leaves out support rather than adding it (a direct quote called "related"); no unrelated quote was
counted as support. The knowledge base's embedding did not separate the labels (its scores are compressed), so the
rule makes no embedding call. Caveat: the rule's word lists were written while reading the 84 pairs, which is why
the fresh test matters; it is small (20 pairs) and many of its quotes repeat earlier ones.

**Finding on the saved debates (v2 runs):** of 48 distinct quote-claim pairs, only 18 bear directly on their claim;
29 are topic-only and 1 is off-topic. In the live runs below, the random case's quotes were all topic-only
(including the dermatoscopy quote), while Sample 3's ECG-criteria quotes were mostly direct. (The live-run counts
in the table were recorded before a fix found in the app check: a fragment of a longer quote cited for the same
claim is now counted once. In the app run of Sample 1 the list showed one guideline sentence three times, whole and
as two fragments; after the fix that run counts 2 topic-only quotes instead of 4.)

### Live runs (gpt-oss-120b)

| Case | Rounds | Challenges (system / own) | Verdict | Quotes word-for-word | Quotes direct / topic / off | Citations | Tokens |
|---|---|---|---|---|---|---|---|
| Random: 2:1 AV block, lobar pneumonia, melanoma, iron deficiency | 1 | ranking, 2 watch-list (3 / 0) | Conduction Disturbance 0.92; melanoma + biopsy in secondary findings | 5/5 | 0 / 4 / 0 | 4/4 | 12.6k |
| STEMI + referred skin | 2 | mimic, referral (2 / 0) | Refer to Specialist (LEAD HYPOTHESIS: MI 0.96, open C1) | 3/5 | 0 / 3 / 0 | 5/5 | 20.9k |
| Sample 2 | 1 | ranking (1 / 1) | Conduction Disturbance 0.99 | - | - | 3/3 | 10.6k |
| Sample 3 | 1 | mimic (1 / 1) | Ventricular Hypertrophy 0.99 | 5/6 | 5 / 1 / 0 | 2/2 | 11.3k |
| Sample 1, before the fix below | 2 | mimic, watch-list (2 / 0) | Refer to Specialist (MI 0.97) | 5/6 | 3 / 0 / 0 | 5/5 | 23.1k |
| Sample 1, after the fix | 1 | mimic, watch-list (2 / 0) | Myocardial Infarction 0.97 | 1/1 | 0 / 1 / 0 | 3/3 | 11.5k |

Observations:
- The random case now raises the melanoma ranking question (C1, "Lower (73.2% vs lead 92.7%)"); the Moderator
  kept the conduction disturbance as lead and listed melanoma with excisional biopsy. MI at 39.7% is now "Lower".
- Every challenge in every run got a ruling (no "not ruled"). The Skeptic's own challenges (sepsis from the white
  count, polycythaemia mimicking LVH) were passed to the clinician by the existing rule.
- **Fix made:** in the first Sample 1 run every mimic counted as "about the lead", so the moderate conduction
  disturbance (63.7%) went to round 2 and the case was referred, although the Moderator's own audit said MI stands.
  Now only a strong (>= 0.70) same-model alternative concerns the lead (as in Moderator rule 4), an open moderate
  mimic goes to the clinician without another round, and the prompt tells the Moderator to accept a mimic when the
  lead stands but must be reported as possibly confounded. Sample 1 then ran in 1 round (MI 0.97).
- The STEMI case (conduction disturbance 80.4%, a strong alternative) is now referred consistently when the mimic
  question stays open, with "LEAD HYPOTHESIS (unresolved): Myocardial Infarction (0.96)" stated, as rule 4 requires.
- The quote check caught the Evidence-Checker quoting the system's own challenge wording ("conduction disturbances
  can mimic or mask infarction patterns") as if it were guideline text; it was marked not found and given no weight.
- Offline checks: 25 unit checks of the candidate builder, Skeptic parsing and Moderator rules pass
  (`evaluation/test_debate_v3_logic.py`); quote and citation counts on all saved v2 runs are unchanged (citations 70/70).
