"""
Checks, in code, that the Evidence-Checker's guideline quotes and citations really come from the retrieved passages.

The LLM is told to quote and cite only the <context> it was given, but a prompt rule cannot guarantee it. This
module compares every quoted sentence and every cited source with the text that retrieval actually returned:

- quote found in a retrieved passage            -> "verified"
- quote found in the debate (an agent's words)  -> "debate"   (a claim being checked, not guideline text)
- quote not word for word, but nearly all its content words are in one passage
                                                -> "paraphrased" (wording differs; reported, still usable)
- quote found nowhere                           -> "not_found" (possibly invented; the Moderator gives it no weight)

Matching ignores case, punctuation and line breaks. A quote counts as found when at least 80% of its word trigrams
occur in the source text, so small wording differences from PDF extraction (hyphenation, ligatures) do not count
as invented. Quotes shorter than 5 words are skipped (probabilities, class names).
"""
import re

MIN_QUOTE_WORDS = 5
MATCH_THRESHOLD = 0.8

# words that do not identify a document (ignored when matching a citation to a retrieved source)
_CITATION_STOPWORDS = {
    "the", "and", "for", "with", "internet", "ncbi", "bookshelf", "guideline", "guidelines", "section", "page",
    "et", "al", "ecg", "xray", "skin", "labs", "from", "context", "retrieved", "passage", "updated",
}


def _words(text: str) -> list:
    # hyphens are dropped so 'work-up' and 'workup' (PDF extraction) compare equal
    text = (text or "").lower().replace("’", "'").replace("‑", "").replace("-", "")
    return re.findall(r"[a-z0-9]+", text)


def _trigrams(words: list) -> set:
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def _found_in(quote_words: list, source_words: list, source_trigrams: set) -> bool:
    if not quote_words:
        return False
    if " ".join(quote_words) in " ".join(source_words):
        return True
    grams = _trigrams(quote_words)
    return bool(grams) and len(grams & source_trigrams) / len(grams) >= MATCH_THRESHOLD


PARAPHRASE_THRESHOLD = 0.8
_STOP = {"the", "and", "of", "in", "a", "an", "to", "is", "are", "for", "with", "on", "or", "that", "this", "be",
         "as", "by", "at", "it", "its", "can", "may", "which", "from"}


def _paraphrased(quote_words: list, passages: list) -> bool:
    """True when at least 80% of the quote's content words occur in one single retrieved passage."""
    content = {w for w in quote_words if w not in _STOP and len(w) > 1}
    if len(content) < 3:
        return False
    return any(len(content & p) / len(content) >= PARAPHRASE_THRESHOLD for p in passages)


def _passage_word_sets(context: str) -> list:
    """Word set of each retrieved passage (the context is split before every '[source]:' label line)."""
    return [set(_words(block)) for block in re.split(r"\n(?=\[.+\]:$)", context or "", flags=re.M) if block.strip()]


def _table_rows(text: str) -> list:
    """Cells of each Markdown table row (header and separator rows dropped)."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.count("|") >= 3):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        if cells and cells[0].lower().startswith("claim"):
            continue
        rows.append(cells)
    return rows


def _quotes(text: str) -> list:
    """Quoted passages (straight or curly double quotes), split at ellipses into separately checkable parts."""
    found = re.findall(r'"([^"\n]{10,600})"|“([^”\n]{10,600})”', text or "")
    parts = []
    for a, b in found:
        for piece in re.split(r"\.\.\.|…", a or b):
            if len(_words(piece)) >= MIN_QUOTE_WORDS:
                parts.append(piece.strip())
    return parts


def _source_labels(context: str) -> list:
    """The '[SOURCE, location]:' labels of the retrieved passages."""
    # greedy up to the final ']:' so labels containing brackets (older 'StatPearls [Internet]') are kept whole
    return [m.group(1) for m in re.finditer(r"^\[(.+)\]:$", context or "", flags=re.M)]


def _citation_candidates(text: str) -> list:
    """Bracketed citations, plus the 'Guideline Source' column (5-column evidence table) with quotes removed."""
    cands = [c for c in re.findall(r"\[([^\]\n]{6,220})\]", text or "") if re.search(r"[A-Za-z]{3}", c)]
    for cells in _table_rows(text):
        if len(cells) >= 5:
            cell = re.sub(r'"[^"]*"|“[^”]*”|\[[^\]]*\]', " ", cells[3])
            # a cell may list several sources ('• StatPearls <br>• Rautaharju et al'): check each one separately
            for src in re.split(r"<br\s*/?>|•|;|\n", cell, flags=re.I):
                src = src.strip(" -,.*")
                src = re.split(r"\.\s+(?=[A-Z][a-z])", src)[0]     # citation only, not the explanation after it
                # a citation names an author, organisation or acronym (capitals) or a year/page (digits)
                if re.search(r"[A-Za-z]{4}", src) and re.search(r"[A-Z][a-z]|[A-Z]{2}|\d", src):
                    cands.append(src)
    out, seen = [], set()
    for c in cands:
        low = c.lower()
        if any(s in low for s in ("not covered", "none retrieved", "n/a", "system check", "answered by backup",
                                  "no passage", "not addressed", "not in <context>", "not in context",
                                  "no guideline", "no relevant", "none")):
            continue
        key = " ".join(_words(c))
        if key and key not in seen:
            seen.add(key)
            out.append(c.strip())
    return out


def _citation_matches(citation: str, labels: list) -> bool:
    """A citation matches when most of its identifying words (author, title words, year) appear in one retrieved
    source label, and its page number, if it gives one, is that label's page."""
    cite = re.sub(r"^\s*(ECG|XRAY|SKIN|LABS)\s*\|\s*", "", citation, flags=re.I)
    page = re.search(r"\b(?:p\.|page)\s*(\d+)", cite, flags=re.I)
    if page:
        cite = cite[:page.end()]        # anything after the page number is explanation, not citation
    words = [w for w in _words(re.sub(r"\b(?:p\.|page)\s*\d+", " ", cite, flags=re.I))
             if w not in _CITATION_STOPWORDS and (len(w) >= 3 or w.isdigit())]
    if not words:
        return True
    for label in labels:
        label_words = set(_words(label))
        hit = sum(w in label_words for w in words) / len(words)
        page_ok = not page or re.search(rf"\b(?:p\.|page)\s*{page.group(1)}\b", label, flags=re.I)
        if hit >= 0.6 and page_ok:
            return True
    return False


def quote_claim_pairs(text: str) -> list:
    """(quote, claim) for every guideline quote in an Evidence-Checker answer. A quote in a table row belongs to
    that row's claim (first column); quotes in the Claim column itself repeat the debate and are skipped. A quote
    outside the table is paired with the rest of its line."""
    pairs = []
    rows = _table_rows(text)
    claim_cells = [cells[0] for cells in rows if len(cells) >= 5]
    for cells in rows:
        if len(cells) >= 5:
            claim = re.sub(r'^\s*\**\s*\d+[.)]\s*', "", cells[0]).strip(' *"')
            for q in _quotes(" | ".join(cells[1:])):
                if not any(q in c for c in claim_cells):
                    pairs.append((q, claim))
        else:
            for q in _quotes(" | ".join(cells)):
                pairs.append((q, " ".join(cells)))
    for line in (text or "").splitlines():
        # the system's own check line repeats quotes; it is not an Evidence-Checker claim
        if not line.strip().startswith("|") and "[System check" not in line:
            for q in _quotes(line):
                pairs.append((q, re.sub(r'"[^"]*"|“[^”]*”', " ", line).strip()))
    return pairs


def check_evidence(text: str, context: str, debate_text: str = "", relevance: bool = True) -> dict:
    """Quote and citation check of one Evidence-Checker answer against the retrieved context; with relevance=True
    every guideline quote is also scored for whether it bears on the claim it is cited for (quote_relevance)."""
    ctx_words = _words(context)
    ctx_grams = _trigrams(ctx_words)
    deb_words = _words(debate_text)
    deb_grams = _trigrams(deb_words)

    # Claim column quotes repeat the debate, so only quotes outside the first column are checked as guideline text
    pairs = quote_claim_pairs(text)

    passages = _passage_word_sets(context)
    verified, from_debate, paraphrased, not_found = [], [], [], []
    guideline_pairs = []
    seen = set()
    for q, claim in pairs:
        qw = _words(q)
        key = " ".join(qw)
        if (key, claim) in seen:
            continue
        first = key not in {k for k, _ in seen}
        seen.add((key, claim))
        if _found_in(qw, ctx_words, ctx_grams):
            kind = verified
        elif _found_in(qw, deb_words, deb_grams):
            kind = from_debate
        elif _paraphrased(qw, passages):
            kind = paraphrased
        else:
            kind = not_found
        if first:
            kind.append(q)
        if kind is verified or kind is paraphrased:
            guideline_pairs.append((q, claim))

    labels = _source_labels(context)
    citations = _citation_candidates(text)
    unmatched = [c for c in citations if not _citation_matches(c, labels)] if labels else list(citations)
    result = {
        "quotes_checked": len(verified) + len(paraphrased) + len(not_found),
        "quotes_verified": len(verified),
        "quotes_paraphrased": paraphrased,
        "quotes_from_debate": len(from_debate),
        "quotes_not_found": not_found,
        "citations_checked": len(citations),
        "citations_matched": len(citations) - len(unmatched),
        "citations_unmatched": unmatched,
    }
    if relevance:
        result.update(score_relevance(guideline_pairs))
    return result


def summary_line(result: dict) -> str:
    """One line appended to the Evidence-Checker's turn, read by the Moderator and shown in the report."""
    parts = []
    if result["quotes_checked"]:
        parts.append(f"{result['quotes_verified']}/{result['quotes_checked']} guideline quotes found word-for-word "
                     "in the retrieved passages")
    else:
        parts.append("no guideline quotes to check")
    if result["citations_checked"]:
        parts.append(f"{result['citations_matched']}/{result['citations_checked']} cited sources match a "
                     "retrieved passage")
    line = "[System check: " + "; ".join(parts) + "."
    if result["quotes_paraphrased"]:
        shown = "; ".join(f'"{q[:90]}"' for q in result["quotes_paraphrased"][:2])
        line += f" Paraphrased, not word for word (content matches a passage): {shown}."
    if result["quotes_not_found"]:
        shown = "; ".join(f'"{q[:90]}"' for q in result["quotes_not_found"][:2])
        line += f" NOT found in any retrieved passage (give no weight): {shown}."
    if result["citations_unmatched"]:
        shown = "; ".join(c[:80] for c in result["citations_unmatched"][:2])
        line += f" Citation not among the retrieved sources (give no weight): {shown}."
    rel = result.get("quote_relevance") or []
    if rel:
        line += (f" Relevance of the real quotes to their claims: {result['quotes_direct']} bear directly on the "
                 f"claim, {result['quotes_related']} only on its topic (background, not support), "
                 f"{result['quotes_irrelevant']} off-topic (give no weight).")
        for label, text in (("related", "Topic only"), ("irrelevant", "Off-topic")):
            shown = [d for d in rel if d["label"] == label][:2]
            if shown:
                line += f" {text}: " + "; ".join(f"'{d['quote'][:70]}' for claim '{d['claim'][:60]}'"
                                                 for d in shown) + "."
    return line + "]"



# ---------------------------------------------------------------------------------------------- quote relevance
#
# A quote can be real (found word for word in a retrieved passage) and still not bear on the claim it is cited for:
# "Dermatoscopy should always be used in the clinical assessment of skin tumors" was quoted as support for "the
# lesion is a melanoma and warrants biopsy". Each guideline quote is therefore paired with its claim (same table
# row) and labelled:
#   direct      the quote bears on what the claim asserts (supports or contradicts it) -> guideline evidence
#   related     same condition or topic, but it does not address the claim's assertion -> background only
#   irrelevant  a different condition or topic                                         -> no weight
#
# The rule follows the two kinds of claim the Evidence-Checker verifies:
#   - a model result only ("the ECG shows LVH (92.8%)"): a guideline can only say that the method detects the
#     condition, so the quote is direct when it names the same condition (or none) AND the method (ECG, chest
#     radiograph, dermoscopy, or ECG signs such as QRS or leads).
#   - a claim that links two conditions ("ST/T changes secondary to hypertrophy"): direct when the quote names the
#     same two conditions.
#   - another assertion beyond the result ("... and warrants biopsy"): direct when the quote contains at least
#     DIRECT_TERM_OVERLAP of the claim's key terms (biopsy, troponin, benign ...).
# A quote that names only other conditions than the claim (or a document title) is not direct; one that names only
# other conditions is irrelevant. Everything else is related.
# The rule was set and evaluated on hand-labelled pairs from saved debates (evaluation/quote_relevance_eval.py). The
# knowledge base's embedding (multilingual-e5-large) was tested as a signal and did not separate the labels (its
# scores are compressed: unrelated text still scores about 0.80), so the rule uses no embedding call.

CONCEPTS = {
    "myocardial infarction": r"myocardial[- ]infarction|myocardial|\bmi\b|infarct\w*|isch(?:a)?emi\w*|\bn?stemi\b",
    "hypertrophy": r"(?:left |right )?(?:ventricular )?hypertroph\w*|\blvh\b",
    "conduction": r"(?:intraventricular )?conduction(?: disturbances?| abnormalit\w+| delay)?|bundle branch block|"
                  r"\blbbb\b|\brbbb\b|\bav block|heart block",
    "st/t change": r"st/t[- ]wave changes?|st/t|st-t|st- and t-wave|st and t wave|st segment|t[- ]waves?|"
                   r"repolari[sz]ation",
    "melanoma": r"melanomas?",
    "basal cell carcinoma": r"basal cell carcinoma|basal cell|\bbcc\b",
    "keratosis": r"(?:benign |seborrh?eic |actinic )?keratos[ie]s?(?:-like)?",
    "nevus": r"melanocytic n(?:a)?ev(?:us|i)|\bn(?:a)?ev(?:us|i)\b",
    "skin cancer": r"skin cancers?|skin tumou?rs?|cutaneous malignanc\w*|malignan\w*|neoplasms?|premalignant",
    "cardiomegaly": r"cardiomegal\w*|enlarged heart|(?:enlarged )?cardi(?:ac|omediastinal) silhouette|cardiothoracic",
    "pulmonary edema": r"pulmonary (?:o)?edema|(?:o)?edema",
    "effusion": r"(?:pleural )?effusions?|pleural fluid",
    "pneumonia": r"pneumonia|consolidat\w*|(?:pulmonary )?infiltra\w*|(?:ill-defined )?opacit\w*",
    "pneumothorax": r"pneumothora\w*",
    "atelectasis": r"atelecta\w*",
    "nodule or mass": r"nodules?|\bmass\b",
}
# a quote about the parent topic is on topic for the child condition ('skin tumours' for a melanoma claim)
PARENT = {"melanoma": "skin cancer", "basal cell carcinoma": "skin cancer"}
# the method that produced a model result, and signs only that method shows
METHOD = r"\becgs?\b|electrocardiogra\w*|\bqrs\b|\bleads?\b|\bwaves?\b|radiograph\w*|x-?ray|\bcxr\b|" \
         r"dermoscop\w*|dermatoscop\w*"
# words that carry no assertion (methods, model wording, hedges); what is left of a claim is its assertion
GENERIC = {
    "ecg", "ecgs", "electrocardiogram", "electrocardiography", "dermoscopy", "dermoscopic", "dermatoscopy",
    "dermatoscopic", "xray", "cxr", "radiograph", "radiography", "chest", "image", "imaging", "model", "probability",
    "patient", "patients", "finding", "findings", "show", "shows", "shown", "seen", "indicate", "indicates",
    "suggest", "suggests", "consistent", "likely", "high", "low", "tier", "primary", "diagnosis", "diagnostic",
    "clinical", "guideline", "guidelines", "should", "may", "can", "also", "not", "this", "these", "those", "has",
    "have", "was", "were", "will", "most", "more", "than", "into", "their", "there", "other", "only", "which", "when",
    "such", "very", "well", "used", "using", "identified", "identify", "abnormal", "abnormality", "abnormalities",
    "however", "therefore", "because", "rather", "does", "even", "often", "less", "especially", "pattern",
    "patterns", "lesion", "lesions", "score", "confidence", "predicted", "compelling", "detected", "result",
    "pulmonary", "left", "right", "ventricular", "cardiac", "heart", "skin", "lung", "lungs", "based", "type",
}
DIRECT_TERM_OVERLAP = 0.2       # share of the claim's assertion terms the quote must contain (set in the eval)
MIN_RELEVANCE_WORDS = 6


def _concepts(text: str, expand: bool = True) -> set:
    low = (text or "").lower()
    found = {name for name, pattern in CONCEPTS.items() if re.search(pattern, low)}
    return found | {PARENT[c] for c in found if c in PARENT} if expand else found


def _terms(text: str) -> set:
    """Assertion terms of a text (6-letter stems) once conditions, methods and generic words are removed."""
    low = (text or "").lower().replace("’", "'")
    for pattern in CONCEPTS.values():
        low = re.sub(pattern, " ", low)
    low = low.replace("-", " ")
    return {w[:6] for w in re.findall(r"[a-z][a-z0-9]+", low)
            if len(w) > 3 and w not in _STOP and w not in GENERIC}


def _looks_like_title(quote: str) -> bool:
    """A document or section title ('Recommendations for ... Part III: Intraventricular Conduction Disturbances')
    names a topic but states nothing."""
    words = re.findall(r"[A-Za-z][A-Za-z/-]*", quote or "")
    long_words = [w for w in words if len(w) > 3]
    return len(long_words) >= 4 and sum(w[0].isupper() for w in long_words) / len(long_words) >= 0.6


def relevance_features(quote: str, claim: str) -> dict:
    cc, qc = _concepts(claim), _concepts(quote)
    ct, qt = _terms(claim), _terms(quote)
    # the claim relates two conditions and the quote names the same two (e.g. ST/T changes and hypertrophy)
    linked = len(_concepts(claim, expand=False) & _concepts(quote, expand=False)) >= 2
    return {"claim_kind": "assertion" if ct else "model result", "same_condition_pair": linked,
            "shared_conditions": sorted(cc & qc), "claim_conditions": sorted(cc), "quote_conditions": sorted(qc),
            "quote_names_method": bool(re.search(METHOD, (quote or "").lower())),
            "quote_is_title": _looks_like_title(quote),
            "term_overlap": round(len(ct & qt) / len(ct), 3) if ct else 0.0, "shared_terms": sorted(ct & qt)}


def relevance_label(f: dict) -> str:
    """direct / related / irrelevant from the features (rule above)."""
    shared = bool(f["shared_conditions"])
    if f["claim_conditions"] and f["quote_conditions"] and not shared:
        return "irrelevant"                          # the quote is about other conditions only
    if f["quote_is_title"]:
        return "related"
    if f["same_condition_pair"]:
        return "direct"
    if f["claim_kind"] == "model result":
        return "direct" if f["quote_names_method"] else "related"
    return "direct" if f["term_overlap"] >= DIRECT_TERM_OVERLAP else "related"


def score_relevance(pairs: list) -> dict:
    """Relevance of each (guideline quote, claim) pair: counts plus the details of every pair."""
    details = []
    keys = [(" ".join(_words(q)), c) for q, c in pairs]
    for (q, c), (key, _) in zip(pairs, keys):
        if len(_words(q)) < MIN_RELEVANCE_WORDS:
            continue
        # a fragment of a longer quote cited for the same claim is the same evidence; count it once
        if any(k != key and key in k and c2 == c for k, c2 in keys):
            continue
        f = relevance_features(q, c)
        details.append({"quote": q[:200], "claim": c[:200], "label": relevance_label(f), **f})
    count = lambda lab: sum(d["label"] == lab for d in details)  # noqa: E731
    return {"quotes_direct": count("direct"), "quotes_related": count("related"),
            "quotes_irrelevant": count("irrelevant"), "quote_relevance": details}
