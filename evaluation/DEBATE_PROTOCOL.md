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
