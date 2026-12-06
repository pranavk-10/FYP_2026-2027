"""
Challenge candidates for the Skeptic, built in code from the model outputs before the Skeptic runs.

Before this module the Skeptic LLM chose its own challenges and rated their likelihood itself. In testing it missed
the question that mattered (in one case it never asked whether a melanoma at 73.2% should lead beside a conduction
disturbance at 92.7%) and inflated weak ones (it rated an MI at 39.7% as "Higher" than the 92.7% lead). Now the
system decides WHAT is challenged and HOW LIKELY the alternative is; the Skeptic LLM only argues each challenge and
may add one of its own.

Candidate types, in priority order (at most MAX_CANDIDATES):
  referral   the lead finding's model raised its referral flag (low confidence / near tie)
  mimic      another strong output of the same multi-label model (ECG, X-ray) may mimic, mask or explain the lead
  ranking    a strong, non-benign finding in a different organ system: should it lead, or stand beside the lead?
  referral   another model's referral flag
  grounding  the Advocate stated image features the models do not report, called the MI acute, or named treatment
  watch-list a finding the model cannot rule out (watch-list tier)

"Likelihood vs lead" is computed from the calibrated probabilities: Higher / Similar / Lower with a margin of
SIMILAR_MARGIN. It is never written by the LLM.
"""
import re

STRONG = 0.70               # strong evidence (same cut-off as the Moderator's rule 1)
BACKING = 0.40              # moderate evidence (Moderator's BACKING_PROBABILITY)
SIMILAR_MARGIN = 0.10       # |alternative - lead| below this is "Similar"
MAX_CANDIDATES = 4
MAX_WATCHLIST = 2
MULTI_LABEL = ("ecg", "xray", "chest_xray")

MODALITY_NAMES = {"ecg": "ECG", "xray": "X-ray", "chest_xray": "X-ray", "dermoscopy": "Skin", "skin": "Skin",
                  "skin_lesion": "Skin"}

# Normal or benign classes never generate a challenge (raw class codes of the three models)
BENIGN_RAW = {"NORM", "No Finding", "bkl", "df", "nv", "vasc"}
BENIGN_WORDS = ("normal", "no finding", "nevus", "benign", "dermatofibroma", "vascular lesion")

# Organ system of each finding: a 'ranking' challenge needs two different systems (ECG MI and X-ray cardiomegaly
# are both cardiac and support each other; ECG MI and a melanoma compete for urgency)
CARDIAC_XRAY = ("cardiomegaly", "edema", "effusion")

# Known reasons why one output of a multi-label model can make another unreliable (general ECG / radiology facts)
MIMICS = {
    frozenset({"myocardial infarction", "conduction disturbance"}):
        "a conduction disturbance such as bundle branch block can mimic or mask infarction patterns",
    frozenset({"ventricular hypertrophy", "st/t-wave changes"}):
        "hypertrophy causes secondary repolarisation (ST/T) changes, so both labels may describe one process",
    frozenset({"myocardial infarction", "st/t-wave changes"}):
        "ST/T-wave changes may be ischaemic or non-specific and overlap with the infarction pattern",
    frozenset({"myocardial infarction", "ventricular hypertrophy"}):
        "hypertrophy patterns can mimic infarction (pseudo-infarction)",
    frozenset({"conduction disturbance", "ventricular hypertrophy"}):
        "hypertrophy and conduction delay produce overlapping patterns",
    frozenset({"conduction disturbance", "st/t-wave changes"}):
        "a conduction disturbance causes secondary ST/T changes",
    frozenset({"pneumonia", "lung consolidation"}): "consolidation is the radiographic sign of pneumonia",
    frozenset({"pneumonia", "pulmonary infiltration"}): "infiltration and pneumonia overlap radiographically",
    frozenset({"pneumonia", "pulmonary edema"}): "oedema and pneumonia can look alike on a radiograph",
    frozenset({"atelectasis (lung collapse)", "lung consolidation"}): "atelectasis and consolidation can look alike",
    frozenset({"lung mass", "pulmonary nodule"}): "a nodule and a mass differ mainly in size",
    frozenset({"cardiomegaly (enlarged heart)", "pleural effusion"}): "effusion can enlarge the cardiac silhouette",
}

# Grounding check of the Advocate's text: image features the models do not output (only flagged when the term is
# not in the patient summary, i.e. the Advocate added it)
FEATURE_TERMS = {
    "ECG wave or lead features": r"st[- ]elevation|st[- ]depression|q[- ]waves?|qrs|pr interval|qt\b|"
                                 r"\bleads? (?:i|ii|iii|avl|avf|avr|v[1-6])\b|t[- ]wave inversion|"
                                 r"\blbbb\b|\brbbb\b|bundle branch block|av block|atrial fibrillation|\bstemi\b",
    "lesion features": r"asymmetr|irregular border|border irregular|pigment network|blue[- ]white|"
                       r"regression structure|ulcerat|globules",
    "X-ray signs or locations": r"(?:right|left|upper|lower|middle) (?:upper |lower |middle )?lobe|"
                                r"cardiothoracic ratio|\bctr\b|air bronchogram|kerley|costophrenic|"
                                r"perihilar|opacit\w*",
}
ACUTE_MI = r"acute (?:myocardial infarction|mi\b|infarct)|\bstemi\b|\bnstemi\b"
# lines that only recommend checking a feature (allowed by the grounding rule) are not flagged
CHECK_WORDS = r"\b(?:check|assess|evaluate|confirm|exclude|rule out|look for|characteri[sz]e|clarify|repeat|" \
              r"obtain|order|consider|recommend|correlat|review)\w*"


def _p(f):
    p = f.get("calibrated_probability", f.get("probability"))
    return float(p) if isinstance(p, (int, float)) else 0.0


def _key(label):
    return (label or "").split("(")[0].strip().lower()


def _parts(input_data):
    if isinstance(input_data.get("modalities"), dict):
        return input_data["modalities"]
    return {input_data.get("modality", ""): input_data}


def image_findings(input_data):
    """Every image-model finding: dicts with label, key, p, tier, modality, benign."""
    out = []
    for modality, data in _parts(input_data).items():
        if modality == "lab_values" or not isinstance(data, dict):
            continue
        for f in (data.get("prediction") or {}).get("findings") or []:
            if isinstance(f, dict) and f.get("label"):
                key = _key(f["label"])
                benign = f.get("raw_class") in BENIGN_RAW or any(w in key for w in BENIGN_WORDS)
                out.append({"label": f["label"], "key": key, "p": _p(f), "tier": f.get("risk_tier"),
                            "modality": str(modality).lower(), "benign": benign})
    return out


def _system(f):
    if f["modality"] == "ecg":
        return "cardiac"
    if f["modality"] in ("xray", "chest_xray"):
        return "cardiac" if any(w in f["key"] for w in CARDIAC_XRAY) else "chest"
    return "skin"


def _mod(modality):
    return MODALITY_NAMES.get(str(modality).lower(), str(modality).upper())


def _pct(p):
    return f"{p * 100:.1f}%"


def likelihood(alt_p, lead_p):
    """Higher / Similar / Lower from the two calibrated probabilities."""
    if lead_p is None:
        return "n/a"
    diff = alt_p - lead_p
    word = "Higher" if diff >= SIMILAR_MARGIN else "Lower" if diff <= -SIMILAR_MARGIN else "Similar"
    return f"{word} ({_pct(alt_p)} vs lead {_pct(lead_p)})"


# ------------------------------------------------------------------------------------------ the lead diagnosis

_LEAD_LINE = re.compile(r"lead diagnosis|primary diagnosis|most compelling|overall primary|primary urgent|"
                        r"primary finding|\(primary\b|primary\)", re.I)
_NEGATED = re.compile(r"\bnot (?:the |a )?(?:primary|lead|most)", re.I)


def find_lead(input_data, advocate_text=""):
    """The finding the Advocate put forward as the lead diagnosis.
    Read from the Advocate's closing 'Lead diagnosis:' line, else from the first line that calls a reported finding
    'primary'; else the most probable non-benign detected finding. Returns a finding dict or None."""
    findings = [f for f in image_findings(input_data) if f["key"]]
    text = re.sub(r"[*_`]", "", advocate_text or "")

    def first_label(line):
        low = line.lower()
        hits = []
        for f in findings:
            names = (f["key"],) + _ALIASES.get(f["key"], ())
            pos = [m.start() for n in names for m in re.finditer(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", low)]
            if pos:
                hits.append((min(pos), -f["p"], f))
        return min(hits, key=lambda h: h[:2])[2] if hits else None

    lines = text.splitlines()
    explicit = [l for l in lines if re.match(r"\s*lead diagnosis\s*:", l, re.I)]
    for line in explicit + [l for l in lines if _LEAD_LINE.search(l) and not _NEGATED.search(l)]:
        f = first_label(line)
        # a heuristic match must be a reported finding (an explicit 'Lead diagnosis:' line is always taken)
        if f and (line in explicit or f["tier"] == "detected" or f["p"] >= BACKING):
            return f
    candidates = [f for f in findings if not f["benign"] and (f["tier"] == "detected" or f["p"] >= STRONG)]
    return max(candidates, key=lambda f: f["p"]) if candidates else None


# short forms agents use for model labels
_ALIASES = {"myocardial infarction": ("mi", "infarction"), "ventricular hypertrophy": ("lvh", "hypertrophy"),
            "conduction disturbance": ("conduction",), "st/t-wave changes": ("st/t", "st-t"),
            "basal cell carcinoma": ("bcc",), "cardiomegaly": ("enlarged heart",)}


# ------------------------------------------------------------------------------------------ candidates

def _referral(modality, data, lead):
    pred = data.get("prediction") or {}
    mod = _mod(modality)
    primary = str(pred.get("primary_diagnosis") or "its result").split(" (below")[0]
    p = pred.get("calibrated_probability", pred.get("probability"))
    reason = (pred.get("abstain_reason") or "low-confidence result").rstrip(".")
    is_lead = bool(lead) and lead["modality"] == str(modality).lower()
    return {"type": "referral", "about_lead": is_lead,
            "challenge": (f"The {mod} model flagged its own result for specialist review ({reason[:90]}); "
                          f"{primary}{f' ({_pct(p)})' if isinstance(p, (int, float)) else ''} must not be "
                          f"treated as settled{' and cannot support the lead diagnosis' if is_lead else ''}."),
            "based_on": f"{mod}: Model referral flag", "alternative": None, "alt_p": None,
            "likelihood": "n/a (reliability flag)", "modality": str(modality).lower(), "priority": 0 if is_lead else 3}


def _grounding(advocate_text, summary_text):
    """Image features, 'acute' MI or treatment named by the Advocate but absent from the patient summary."""
    from state import TREATMENT_TERMS
    summary = (summary_text or "").lower()
    found = {}
    for line in re.sub(r"[*_`]", "", advocate_text or "").splitlines():
        low = line.lower()
        checking = re.search(CHECK_WORDS, low) or re.match(r"\s*\d+[.)]", low)
        for kind, pattern in FEATURE_TERMS.items():
            m = re.search(pattern, low)
            if m and not checking and m.group(0) not in summary:
                found.setdefault(kind, []).append(m.group(0).strip())
        if re.search(ACUTE_MI, low) and "acute or old" not in low and not checking:
            found.setdefault("an MI called acute (the model cannot tell acute from old)", [])
        for t in TREATMENT_TERMS:
            if re.search(r"(?<![a-z])" + re.escape(t), low):
                found.setdefault("treatment", []).append(t)
    if not found:
        return None
    found = [k + (" (" + ", ".join(f"'{t}'" for t in dict.fromkeys(v)) + ")" if v else "")
             for k, v in found.items()]
    return {"type": "grounding", "about_lead": False,
            "challenge": ("The Advocate's argument states " + ", ".join(found[:3]) + ", which the models do not "
                          "report; this must be given no weight or reworded as something a clinician should check."),
            "based_on": "none (Advocate's wording, not a model output)", "alternative": None, "alt_p": None,
            "likelihood": "n/a (wording)", "modality": None, "priority": 4}


def build_candidates(input_data, advocate_text="", summary_text=""):
    """Challenge candidates for round 1, numbered C1, C2, ... in priority order. Returns (lead, candidates)."""
    findings = image_findings(input_data)
    lead = find_lead(input_data, advocate_text)
    lead_p = lead["p"] if lead else None
    lead_name = f"{lead['label']} ({_pct(lead['p'])})" if lead else "the lead diagnosis"
    cands = []

    # referral flags
    for modality, data in _parts(input_data).items():
        if modality != "lab_values" and isinstance(data, dict) and (data.get("prediction") or {}).get("abstain"):
            cands.append(_referral(modality, data, lead))

    for f in findings:
        if lead and f["label"] == lead["label"] and f["modality"] == lead["modality"]:
            continue
        if f["benign"]:
            continue
        mod = _mod(f["modality"])
        name = f"{mod} {f['label']} ({_pct(f['p'])})"
        strong = f["tier"] == "detected" or f["p"] >= STRONG
        same_model = lead and f["modality"] == lead["modality"]
        if same_model and lead["modality"] in MULTI_LABEL and strong and f["p"] >= BACKING:
            why = MIMICS.get(frozenset({lead["key"], f["key"]})) or \
                MIMICS.get(frozenset({lead["label"].lower(), f["label"].lower()})) or \
                "both are independent outputs of the same multi-label model"
            # only a strong (>= 0.70) alternative can threaten the lead (Moderator rule 4: two strong findings
            # that conflict about one organ system); a moderate one is checked by the clinician
            cands.append({"type": "mimic", "about_lead": f["p"] >= STRONG,
                          "challenge": (f"{name} is also a strong output of the {mod} model, and {why}: is "
                                        f"{lead_name} reliable as the lead, or do both conditions coexist?"),
                          "based_on": f"{mod}: {f['label']} {_pct(f['p'])}", "alternative": f["label"],
                          "alt_p": f["p"], "likelihood": likelihood(f["p"], lead_p) + "; independent outputs",
                          "modality": f["modality"], "priority": 1, "sort": -f["p"]})
        elif lead and not same_model and f["p"] >= STRONG and _system(f) != _system(lead):
            cands.append({"type": "ranking", "about_lead": True,
                          "challenge": (f"{name} is a strong finding in a different organ system: should it "
                                        f"lead instead of {lead_name}, or be reported beside it as equally "
                                        "urgent?"),
                          "based_on": f"{mod}: {f['label']} {_pct(f['p'])}", "alternative": f["label"],
                          "alt_p": f["p"], "likelihood": likelihood(f["p"], lead_p) + "; different models",
                          "modality": f["modality"], "priority": 2, "sort": -f["p"]})
        elif f["tier"] == "watchlist":
            cands.append({"type": "watch-list", "about_lead": False,
                          "challenge": (f"{name} is on the watch-list (the model cannot rule it out): does it need "
                                        "its own diagnostic follow-up?"),
                          "based_on": f"{mod}: {f['label']} {_pct(f['p'])}", "alternative": f["label"],
                          "alt_p": f["p"], "likelihood": likelihood(f["p"], lead_p),
                          "modality": f["modality"], "priority": 5, "sort": -f["p"]})

    g = _grounding(advocate_text, summary_text)
    if g:
        cands.append(g)

    cands.sort(key=lambda c: (c["priority"], c.get("sort", 0)))
    watch = [c for c in cands if c["type"] == "watch-list"][MAX_WATCHLIST:]
    cands = [c for c in cands if c not in watch][:MAX_CANDIDATES]
    for i, c in enumerate(cands, 1):
        c["id"] = f"C{i}"
        c["source"] = "system"
        c.pop("sort", None)
        c.pop("priority", None)
    return lead, cands


def own_challenge_likelihood(based_on, input_data, lead):
    """Likelihood of the Skeptic's own challenge from the finding it names, or None if it names none."""
    text = f" {(based_on or '').lower()} "
    hits = [f for f in image_findings(input_data) if f["key"] and f["key"] in text]
    if not hits:
        return None, None
    f = max(hits, key=lambda h: len(h["key"]))
    return f, likelihood(f["p"], lead["p"] if lead else None)
