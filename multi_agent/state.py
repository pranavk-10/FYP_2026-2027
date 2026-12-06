import operator
import re
from typing import Annotated, Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

def clean_response(text: str) -> str:
    """Removes <think>...</think> blocks from the model output and normalizes unicode characters."""
    cleaned = re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.DOTALL)
    # Normalize common typographic unicode characters and special spaces
    cleaned = (cleaned.replace('\u2011', '-')
                      .replace('\u2013', '-')
                      .replace('\u2014', '--')
                      .replace('\u2018', "'")
                      .replace('\u2019', "'")
                      .replace('\u201c', '"')
                      .replace('\u201d', '"')
                      .replace('\u202f', ' ')
                      .replace('\u00a0', ' ')
                      .replace('\u2009', ' ')
                      .replace('\u200b', ''))
    # Remove any stray non-Latin CJK ideographs that cause Windows terminal crashes
    cleaned = re.sub(r'[\u4e00-\u9fff\u3000-\u303f]', '', cleaned)
    return cleaned.strip()

# Shared instruction for every agent: the CNNs output class probabilities only, so agents must
# not present image features (waves, leads, lesion borders, X-ray locations) as observed.
GROUNDING_RULE = (
    "GROUNDING RULE: Use only the diagnoses, probabilities and evidence listed in the Patient Clinical Summary "
    "and the debate. The image models output class probabilities only; they do not measure individual ECG waves "
    "or leads, lesion borders or pigment patterns, or X-ray locations or ratios. Evidence sentences from the models "
    "describe what the predicted class means, not measurements made on this image. Never state such features as "
    "observed; you may mention them only as things a clinician should check. Never make a diagnosis more specific "
    "than the model output (for example, do not call an MI 'acute' when the model says acute or old), and do not "
    "call a finding acute or chronic unless a model says so. "
    "Treat a 'Model referral flag' as a strong reason for caution. "
    "Quote each probability exactly as listed, next to its own finding. "
    "Recommend only diagnostic next steps (laboratory tests, repeat or further imaging, specialist review). Never "
    "recommend treatment such as reperfusion, thrombolysis, PCI, anticoagulation, antiplatelets or other drugs: "
    "this is a decision-support tool and the models cannot establish acuity."
)

# Treatment terms the Moderator must not recommend (checked in code as a safety net)
TREATMENT_TERMS = ("reperfusion", "thromboly", "fibrinoly", "pci", "angioplasty", "stent", "anticoagul",
                   "antiplatelet", "heparin", "aspirin", "nitroglycerin", "beta-blocker", "statin therapy")


def _top_differential(pred: Dict[str, Any], n: int = 3) -> List[str]:
    """Top-n diagnoses with calibrated probabilities from a CNN prediction's findings list."""
    findings = pred.get("findings") or []
    items = []
    for f in findings:
        if not isinstance(f, dict) or "label" not in f:
            continue
        p = f.get("calibrated_probability", f.get("probability"))
        if isinstance(p, (int, float)):
            items.append((f["label"], float(p)))
    items.sort(key=lambda x: x[1], reverse=True)
    return [f"{label} {p * 100:.1f}%" for label, p in items[:n]]


def _summarize_modality(name: str, data: Dict[str, Any], lines: List[str]) -> None:
    """Appends the summary lines for one CNN modality output."""
    pred = data.get("prediction", {}) or {}
    diag = pred.get("primary_diagnosis", "Unknown")
    prob = pred.get("calibrated_probability", pred.get("probability", 0)) or 0
    norm = pred.get("normality_score")
    if "primary_diagnosis" not in pred:
        # older/minimal inputs: fall back to the highest-probability finding
        top = sorted((f for f in pred.get("findings") or [] if isinstance(f, dict) and "label" in f),
                     key=lambda f: f.get("calibrated_probability", f.get("probability", 0)) or 0, reverse=True)
        if top:
            diag = top[0]["label"]
            prob = top[0].get("calibrated_probability", top[0].get("probability", 0)) or 0

    summary_line = f"• [{name.upper()}] Primary Diagnosis: {diag} ({prob*100:.1f}%)"
    if norm is not None:
        summary_line += f" | Normality Score: {norm*100:.1f}%"
    lines.append(summary_line)

    top = _top_differential(pred)
    if len(top) > 1:
        lines.append(f"   Top Differential: {', '.join(top)}")

    watchlist = pred.get("watchlist_conditions", [])
    if watchlist:
        lines.append(f"   Watchlist Conditions: {', '.join(watchlist[:4])}")

    if pred.get("abstain"):
        reason = pred.get("abstain_reason") or "low-confidence result"
        lines.append(f"   Model referral flag: specialist review advised ({reason})")

    ev = data.get("evidence", {}) or {}
    pos = ev.get("positive_findings", [])
    # the referral line is shown above, so skip it here and show the next negative finding
    neg = [n for n in ev.get("negative_findings", []) if not str(n).startswith("[REFER]")]
    if pos:
        lines.append(f"   Positive Evidence: {'; '.join(pos[:2])}")
    if neg:
        lines.append(f"   Negative Evidence: {'; '.join(neg[:1])}")


def format_patient_summary(input_data: Dict[str, Any]) -> str:
    """
    Condenses the raw CNN/OCR JSON into concise, high-signal medical bullet points.
    Prevents Groq ITPM (input tokens per minute) rate limit errors caused by dumping
    massive duplicated 20-class float arrays.
    """
    if not isinstance(input_data, dict):
        return str(input_data)

    lines = []

    # Check if multimodal combined
    modalities = input_data.get("modalities", {})
    if modalities:
        for mod_name, mod_info in modalities.items():
            if mod_name == "lab_values" or not isinstance(mod_info, dict):
                continue
            _summarize_modality(mod_name, mod_info, lines)

        # Include lab values if present
        labs = modalities.get("lab_values", {})
        if labs and isinstance(labs, dict) and "error" not in labs:
            # Lead with the out-of-range count so agents do not describe a partly abnormal panel as "all normal"
            abnormal = labs.get("other_abnormalities") or []
            unverified = labs.get("unverified_values") or []
            checked = len([f for f in (labs.get("flags") or {}).values()
                           if isinstance(f, dict) and f.get("flag") != "unverified"]) or None
            if abnormal:
                total = f" of {checked}" if checked else ""
                lines.append(f"• [LABS] {len(abnormal)}{total} CBC values out of range: {'; '.join(abnormal[:6])}")
            elif checked:
                lines.append(f"• [LABS] All {checked} extracted CBC values are within their reference ranges.")
            if unverified:
                lines.append(f"   Unreadable lab values (do not interpret, check the original report): "
                             f"{'; '.join(unverified[:3])}")
            lab_items = []
            for k in ["hemoglobin", "wbc_count", "platelets"]:
                if k in labs and labs[k]:
                    lab_items.append(f"{k.capitalize()}: {labs[k].get('value')} {labs[k].get('unit')} ({labs[k].get('flag')})")
            if lab_items:
                prefix = "   Key values" if (abnormal or checked) else "• [LABS]"
                lines.append(f"{prefix}: {', '.join(lab_items)}")
    else:
        # Single modality
        _summarize_modality(input_data.get("modality", "Unknown"), input_data, lines)

    return "\n".join(lines) if lines else str(input_data)[:400]

class ChallengeRuling(BaseModel):
    """The Moderator's ruling on one numbered Skeptic challenge."""
    id: str = Field(description="The Skeptic's challenge ID, e.g. 'C1'")
    challenge: str = Field(description="The challenge in under 20 words")
    based_on: str = Field(description="The model finding the challenge's ALTERNATIVE rests on (not the lead "
                                      "finding), written as in the summary, e.g. 'ECG: Conduction Disturbance "
                                      "63.7%' or 'ECG: Model referral flag'; 'none' if it rests on no reported finding")
    about_lead: bool = Field(description="True only if accepting this challenge would change final_verdict")
    ruling: Literal["accepted", "rejected", "open"] = Field(
        description="accepted: the challenge holds and the verdict or findings were adjusted; rejected: the "
                    "probabilities or the evidence check answer it; open: it rests on a reported finding and "
                    "cannot be decided from the evidence so far")
    reason: str = Field(description="Under 25 words: the probability, flag or evidence check that decided it")


class ModeratorDecision(BaseModel):
    """What the Moderator LLM returns (structured output)."""
    final_verdict: str = Field(description="The validated primary diagnosis or 'Refer to Specialist / Inconclusive'")
    confidence_score: float = Field(description="Final calibrated confidence score between 0.0 and 1.0")
    audit_trail: str = Field(description="Explanation of why this diagnosis was chosen and the next steps. "
                                         "At most 120 words.")
    action: str = Field(description="'finalize' or 'continue_debate' (the system sets the final value from the "
                                    "challenge rulings)")
    secondary_findings: List[str] = Field(
        default_factory=list,
        description="Other clinically relevant findings, at most 4, one per item, each under 25 words, as "
                    "'MODALITY: finding (probability) - recommended follow-up'. Include findings from modalities "
                    "not used for the final_verdict.")
    challenge_rulings: List[ChallengeRuling] = Field(
        default_factory=list,
        description="One ruling per numbered challenge being decided this round (see the instructions)")


class ModeratorVerdict(ModeratorDecision):
    """The verdict returned to the API: the LLM decision plus fields filled in code."""
    open_questions: List[str] = Field(default_factory=list,
                                      description="Unresolved questions about secondary findings, for the clinician")
    challenge_log: List[Dict[str, Any]] = Field(default_factory=list,
                                                description="Every Skeptic challenge with its final ruling, set in code")
    debate_metrics: Dict[str, Any] = Field(default_factory=dict, description="Debate statistics, set in code")
    quote_checks: List[Dict[str, Any]] = Field(default_factory=list,
                                               description="Each guideline quote with its claim and relevance label")


class DiagnosticState(TypedDict):
    input_data: Dict[str, Any]
    current_round: int
    max_rounds: int
    debate_history: Annotated[List[str], operator.add]
    retrieved_context: Optional[str]
    verdict: Optional[ModeratorVerdict]
    # Every Skeptic challenge with its latest ruling (replaced by the Moderator each round), see nodes/moderator.py
    challenges: Optional[List[Dict[str, Any]]]
    # Round-1 challenges: the system's candidates (challenges.py) plus the Skeptic's own, with type and likelihood
    skeptic_challenges: Optional[List[Dict[str, Any]]]
    # The finding the Advocate put forward as the lead diagnosis (label, p, modality), read in code
    lead_finding: Optional[Dict[str, Any]]
    # Final verdict text after round 1, to report whether later rounds changed it
    round1_verdict: Optional[str]
    # One entry per LLM call: {agent, round, model, tokens}
    llm_calls: Annotated[List[Dict[str, Any]], operator.add]
    # Rulings on IDs that were not carried into the round (new challenges), counted for the metrics
    ignored_challenges: Annotated[int, operator.add]
    # One quote/citation check per Evidence-Checker turn (verification.py)
    evidence_checks: Annotated[List[Dict[str, Any]], operator.add]


def carried_questions(challenges: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Challenges the Moderator left open and carried into the next round (at most 2, see nodes/moderator.py)."""
    return [c for c in (challenges or []) if c.get("carried") and c.get("ruling") == "open"]


def format_questions(questions: List[Dict[str, Any]]) -> str:
    """'C2: <challenge> (based on ...)' lines for the round-2 prompts."""
    return "\n".join(f"- {q['id']}: {q['challenge']} (based on {q.get('based_on') or 'n/a'})" for q in questions)
