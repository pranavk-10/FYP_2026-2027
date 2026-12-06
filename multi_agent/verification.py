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


def check_evidence(text: str, context: str, debate_text: str = "") -> dict:
    """Quote and citation check of one Evidence-Checker answer against the retrieved context."""
    ctx_words = _words(context)
    ctx_grams = _trigrams(ctx_words)
    deb_words = _words(debate_text)
    deb_grams = _trigrams(deb_words)

    # Claim column quotes repeat the debate, so only quotes outside the first column are checked as guideline text
    rows = _table_rows(text)
    claim_cells = {cells[0] for cells in rows if len(cells) >= 5}
    checked_text = "\n".join(" | ".join(cells[1:]) if len(cells) >= 5 else " | ".join(cells) for cells in rows)
    outside_table = "\n".join(l for l in (text or "").splitlines() if not l.strip().startswith("|"))
    quotes = [q for q in _quotes(checked_text + "\n" + outside_table) if not any(q in c for c in claim_cells)]

    passages = _passage_word_sets(context)
    verified, from_debate, paraphrased, not_found = [], [], [], []
    seen = set()
    for q in quotes:
        qw = _words(q)
        key = " ".join(qw)
        if key in seen:
            continue
        seen.add(key)
        if _found_in(qw, ctx_words, ctx_grams):
            verified.append(q)
        elif _found_in(qw, deb_words, deb_grams):
            from_debate.append(q)
        elif _paraphrased(qw, passages):
            paraphrased.append(q)
        else:
            not_found.append(q)

    labels = _source_labels(context)
    citations = _citation_candidates(text)
    unmatched = [c for c in citations if not _citation_matches(c, labels)] if labels else list(citations)
    return {
        "quotes_checked": len(verified) + len(paraphrased) + len(not_found),
        "quotes_verified": len(verified),
        "quotes_paraphrased": paraphrased,
        "quotes_from_debate": len(from_debate),
        "quotes_not_found": not_found,
        "citations_checked": len(citations),
        "citations_matched": len(citations) - len(unmatched),
        "citations_unmatched": unmatched,
    }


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
    return line + "]"
