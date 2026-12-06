"""Offline checks of debate protocol v3 (no LLM calls): challenge candidates (challenges.py), Skeptic reply parsing,
Moderator rulings on system challenges, and the quote/citation check on saved runs.
Run from the repository root:  python evaluation/test_debate_v3_logic.py
"""
import json, sys
sys.path.insert(0, "multi_agent")
from dotenv import load_dotenv; load_dotenv()
from verification import check_evidence
from state import ModeratorVerdict, ChallengeRuling
from nodes.skeptic import parse_reply, _own_challenges, render
from nodes import moderator as M
from challenges import build_candidates
fails = 0
def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name); fails += (not cond)

# ---------- 1. regression: quote/citation counts on saved runs
runs = json.load(open('evaluation/results/debate_v2_tests.json', encoding='utf-8')) + [json.load(open('evaluation/results/debate_v2_random_case.json', encoding='utf-8'))]
tq = tv = tc = tm = 0; rel = {"direct": 0, "related": 0, "irrelevant": 0}
for r in runs:
    hist = r["transcript"]
    for i, t in enumerate(hist):
        if t.startswith("Evidence-Checker"):
            body = t.split("\n\n[System check")[0]
            deb = "\n".join(h for h in hist[:i] if not h.startswith("Evidence-Checker"))
            c = check_evidence(body, r.get("retrieved_context") or "", deb)
            tq += c["quotes_checked"]; tv += c["quotes_verified"]; tc += c["citations_checked"]; tm += c["citations_matched"]
            for k in rel: rel[k] += c["quotes_" + k]
print(f"quotes verified {tv}/{tq}, citations {tm}/{tc}, relevance {rel}")
check("citations all matched on saved runs", tm == tc)

# ---------- 2. Skeptic reply parsing
reply = """**C1:** Melanoma at 73.2% is malignant and time-sensitive; it deserves co-primary status. Biopsy settles it.
C2: Weak: MI is on the watch-list only; troponin and a repeat ECG would settle it.
| C3 | Hypertrophy at 17.8% is low; echocardiography would exclude it. |
C4 (own): Iron-deficiency anaemia | based on: LABS: Hemoglobin 9.1 g/dL (low) | low Hb with microcytosis needs
iron studies.
Conclusion: The Advocate should report melanoma beside the conduction disturbance."""
args, own, concl = parse_reply(reply)
check("parse args C1-C3", set(args) == {"C1", "C2", "C3"} and "Biopsy" in args["C1"])
check("parse own + wrapped line", len(own) == 1 and "iron studies" in own[0][1])
check("parse conclusion", concl.startswith("The Advocate"))
inp = {"modalities": {
  "ecg": {"prediction": {"findings": [{"label": "Conduction Disturbance", "calibrated_probability": 0.927, "risk_tier": "detected"},
                                      {"label": "Myocardial Infarction", "calibrated_probability": 0.397, "risk_tier": "watchlist"},
                                      {"label": "Ventricular Hypertrophy", "calibrated_probability": 0.178, "risk_tier": "watchlist"}], "abstain": False}},
  "dermoscopy": {"prediction": {"findings": [{"label": "Melanoma", "calibrated_probability": 0.732, "risk_tier": "detected", "raw_class": "mel"}], "abstain": False}},
  "lab_values": {"other_abnormalities": ["Hemoglobin 9.1 g/dL - low"]}}}
lead, cands = build_candidates(inp, "Primary diagnosis: Conduction Disturbance (92.7%)\nLead diagnosis: Conduction Disturbance", "")
check("random case: lead CD, C1 ranking melanoma", lead["label"] == "Conduction Disturbance" and cands[0]["type"] == "ranking")
own_c = _own_challenges(own, cands, inp, lead, 1)
check("own challenge numbered after candidates, lab likelihood", own_c and own_c[0]["id"] == f"C{len(cands)+1}" and own_c[0]["likelihood"].startswith("n/a (blood"))
txt = render(cands, own_c, args, concl)
check("render table rows", txt.count("\n| C") == len(cands) + 1 and "Likelihood vs lead" in txt)
# duplicate own challenge (repeats a listed finding) is dropped
dup = _own_challenges([("C4", "Melanoma | based on: SKIN: Melanoma 73.2% | malignant")], cands, inp, lead, 1)
check("own challenge repeating a listed one dropped", dup == [])
# explicit Lead diagnosis line wins over earlier 'primary' mentions
lead2, _ = build_candidates(inp, "Melanoma 73.2% (primary concern)\nLead diagnosis: Conduction Disturbance", "")
check("explicit 'Lead diagnosis:' line wins", lead2["label"] == "Conduction Disturbance")

# ---------- 3. Moderator rulings on system candidates
raised = {c["id"]: c for c in cands + own_c}
ids = list(raised)
def ruling(i, r, reason="x", based="none", about=False):
    return ChallengeRuling(id=i, challenge="c", based_on=based, about_lead=about, ruling=r, reason=reason)
v = ModeratorVerdict(final_verdict="Conduction Disturbance", confidence_score=0.9, audit_trail="", action="finalize",
                     challenge_rulings=[ruling("C1", "open"), ruling("C2", "open"), ruling("C3", "rejected"),
                                        ruling("C9", "open")])
ch, _ = M._first_round_rulings(v, raised, inp)
byid = {c["id"]: c for c in ch}
check("ranking open -> for the clinician, not carried", byid["C1"]["system_rule"] == "for the clinician" and not byid["C1"]["carried"])
check("watch-list open -> for the clinician", byid["C2"]["system_rule"] == "for the clinician")
check("based_on from code, not LLM", byid["C1"]["based_on"].startswith("Skin: Melanoma"))
check("unraised ID C9 ignored", "C9" not in byid)
check("own challenge not ruled reported", byid[own_c[0]["id"]]["ruling"] == "not ruled")
check("no round 2 from ranking/watch-list", not M.carried_questions(ch))

# mimic: probability-only rejection re-opened and carried; grounding open -> accepted
inp2 = {"modalities": {"ecg": {"prediction": {"findings": [
    {"label": "Myocardial Infarction", "calibrated_probability": 0.967, "risk_tier": "detected"},
    {"label": "Conduction Disturbance", "calibrated_probability": 0.804, "risk_tier": "detected"}], "abstain": False}}}}
lead3, c3 = build_candidates(inp2, "Lead diagnosis: Myocardial Infarction\nThe ECG shows ST-elevation in leads V1-V4; start reperfusion.", "")
check("STEMI: mimic + grounding candidates", [c["type"] for c in c3] == ["mimic", "grounding"])
check("grounding names features and treatment", "ST" in c3[1]["challenge"].upper() and "reperfusion" in c3[1]["challenge"])
raised3 = {c["id"]: c for c in c3}
v3 = ModeratorVerdict(final_verdict="Myocardial Infarction", confidence_score=0.96, audit_trail="", action="finalize",
                      challenge_rulings=[ruling("C1", "rejected", "MI 96.7% outweighs CD 80.4%"), ruling("C2", "open")])
ch3, _ = M._first_round_rulings(v3, raised3, inp2)
b3 = {c["id"]: c for c in ch3}
check("mimic probability-only rejection re-opened and carried", b3["C1"]["ruling"] == "open" and b3["C1"]["carried"] and b3["C1"]["about_lead"])
check("grounding open -> accepted by rule", b3["C2"]["ruling"] == "accepted" and b3["C2"]["system_rule"] == "grounding rule")
# old transcripts (no skeptic_challenges in state) still work
old = M._raised({"debate_history": ["Advocate: x", "Skeptic: table" + chr(10) + "| C1 | MI | mech | clue | Higher |\n| C2 | LVH | m | c | Lower |"]})
check("fallback parse of old Skeptic tables", set(old) == {"C1", "C2"})


# ---------- 4. moderate vs strong mimic
inp4 = {"modalities": {"ecg": {"prediction": {"findings": [
    {"label": "Myocardial Infarction", "calibrated_probability": 0.978, "risk_tier": "detected"},
    {"label": "Conduction Disturbance", "calibrated_probability": 0.637, "risk_tier": "detected"}], "abstain": False}}}}
l4, c4 = build_candidates(inp4, "Lead diagnosis: Myocardial Infarction", "")
check("Sample-1 mimic (CD 63.7%) not about the lead", c4[0]["type"] == "mimic" and c4[0]["about_lead"] is False)
v4 = ModeratorVerdict(final_verdict="Myocardial Infarction", confidence_score=0.97, audit_trail="", action="finalize",
                      challenge_rulings=[ruling("C1", "open", "evidence does not resolve coexistence")])
ch4, _ = M._first_round_rulings(v4, {c["id"]: c for c in c4}, inp4)
check("moderate mimic open -> clinician, no round 2", ch4[0]["system_rule"] == "for the clinician" and not M.carried_questions(ch4))
check("STEMI mimic (CD 80.4%) about the lead", c3[0]["about_lead"] is True)
v5 = ModeratorVerdict(final_verdict="Myocardial Infarction", confidence_score=0.96, audit_trail="", action="finalize",
                      challenge_rulings=[ruling("C1", "open", "unsettled"), ruling("C2", "accepted")])
ch5, _ = M._first_round_rulings(v5, raised3, inp2)
check("strong mimic open -> carried to round 2", M.carried_questions(ch5) and M.carried_questions(ch5)[0]["id"] == "C1")
oc = _own_challenges([("C3", "Sepsis | based on: CBC: WBC 18500 | argument: infection markers")], [], inp, lead, 1)
check("own argument prefix stripped", oc[0]["argument"] == "infection markers")

print("FAILURES:", fails)
sys.exit(1 if fails else 0)
