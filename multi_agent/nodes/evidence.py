import os
import re
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import SystemMessage, HumanMessage
from llm import invoke, backup_note, call_record
from state import DiagnosticState, clean_response, GROUNDING_RULE, carried_questions, format_patient_summary
from verification import check_evidence, summary_line
from rag_config import INDEX_NAME, MIN_RELEVANCE, NO_RELEVANT_PASSAGE, RETRIEVAL_UNAVAILABLE, get_embeddings
from dotenv import load_dotenv

load_dotenv()

# CNN modality names -> Pinecone "modality" metadata values
MODALITY_ALIASES = {"ecg": "ecg", "xray": "xray", "chest_xray": "xray",
                    "dermoscopy": "skin", "skin_lesion": "skin", "skin": "skin"}
CONTEXT_CHAR_LIMIT = 2400           # single-modality context budget (about 3 passages of the v2 index)
MULTIMODAL_CHAR_PER_MODALITY = 1200  # per-modality budget when several modalities are present


def target_modalities(input_data: dict) -> list:
    """Guideline modalities to search: one per imaging modality in the case (multimodal aware)."""
    modalities = input_data.get("modalities")
    if isinstance(modalities, dict) and modalities:
        raw = [name for name in modalities if name != "lab_values"]
    else:
        raw = [input_data.get("modality", "xray")]
    targets = []
    for name in raw:
        mapped = MODALITY_ALIASES.get(str(name).lower())
        if mapped and mapped not in targets:
            targets.append(mapped)
    return targets


def _citation(metadata: dict) -> str:
    """'<document citation>, <page or section>' for v2 passages; '<title>, Page n' for the v1 index."""
    if metadata.get("citation"):
        # square brackets inside a citation (e.g. 'StatPearls [Internet]') would end the '[source]:' label early
        text = f"{metadata['citation']}, {metadata.get('location', '')}".rstrip(", ")
        return text.replace("[", "(").replace("]", ")")
    return f"{metadata.get('document_title', 'Clinical guideline')}, Page {metadata.get('page_number', 'N/A')}"


def _format_docs(docs, char_budget: int, label: str = None) -> list:
    """Formats retrieved chunks with source citations, capped at char_budget characters."""
    blocks, total = [], 0
    for d in docs:
        # v2 passages start with a '[document | section]' line for the embedding; the citation replaces it here
        content = re.sub(r"^\[[^\]\n]*\]\n", "", d.page_content.strip())
        if total + len(content) > char_budget:
            content = content[:max(0, char_budget - total)] + "..."
        prefix = f"{label.upper()} | " if label else ""
        blocks.append(f"[{prefix}{_citation(d.metadata)}]:\n{content}")
        total += len(content)
        if total >= char_budget:
            break
    return blocks


def _search(vector_store, query: str, k: int, modality: str = None) -> list:
    """Top-k passages, keeping only those at or above MIN_RELEVANCE (cosine similarity)."""
    kwargs = {"k": k}
    if modality:
        kwargs["filter"] = {"modality": modality}
    hits = vector_store.similarity_search_with_score(query, **kwargs)
    kept = [d for d, score in hits if score >= MIN_RELEVANCE]
    best = max((s for _, s in hits), default=0.0)
    print(f"  [{modality or 'any'}] '{query}': {len(kept)}/{len(hits)} passages >= {MIN_RELEVANCE} (best {best:.3f})")
    return kept


def build_retrieved_context(vector_store, queries: dict, fallback_query: str, modalities: list) -> str:
    """Retrieves guideline passages per modality and per finding: one search for each of the modality's top
    findings, so every finding gets its own passage (a single combined query let one finding take all slots).
    A finding whose passages all fall below MIN_RELEVANCE gets an explicit 'no relevant passage' line,
    so the Evidence-Checker does not cite off-topic text."""
    if not modalities:
        return "\n\n".join(_format_docs(_search(vector_store, fallback_query, 3), CONTEXT_CHAR_LIMIT))
    single = len(modalities) == 1
    per_query = 2 if single else 1          # passages kept per finding
    budget = CONTEXT_CHAR_LIMIT if single else MULTIMODAL_CHAR_PER_MODALITY
    blocks = []
    for modality in modalities:
        chosen, seen = [], set()
        for query in queries.get(modality) or [fallback_query]:
            kept = [d for d in _search(vector_store, query, 3, modality) if d.page_content not in seen]
            if not kept:
                blocks.append(f"[{modality.upper()}]: {NO_RELEVANT_PASSAGE} for '{query}'.")
            for d in kept[:per_query]:
                seen.add(d.page_content)
                chosen.append(d)
        if single:
            blocks.extend(_format_docs(chosen, budget))
        elif chosen:
            # split the modality budget so every finding's passage is shown, not only the first one
            each = max(400, budget // len(chosen))
            for d in chosen:
                blocks.extend(_format_docs([d], each, label=modality))
    return "\n\n".join(blocks)


MAX_FINDINGS_PER_MODALITY = 2   # one search per finding; 2 keeps the Evidence-Checker prompt within Groq's 8k TPM


def _labels_for(pred: dict, n: int = MAX_FINDINGS_PER_MODALITY) -> list:
    """Highest-probability detected and watch-list labels of one model output (parentheses removed).
    When the model detected nothing, its own primary result (e.g. 'No Finding') is searched instead of its
    lowest-probability labels, which had pulled pneumonia/pneumothorax passages into normal X-ray cases."""
    findings = [f for f in (pred.get("findings") or []) if isinstance(f, dict) and f.get("label")]
    prob = lambda f: f.get("calibrated_probability", f.get("probability", 0)) or 0  # noqa: E731
    chosen = sorted((f for f in findings if f.get("risk_tier") in ("detected", "watchlist")), key=prob, reverse=True)
    if chosen:
        return [f["label"].split("(")[0].strip() for f in chosen[:n]]
    if pred.get("primary_diagnosis"):
        return [str(pred["primary_diagnosis"]).split("(")[0].strip()]
    return [f["label"].split("(")[0].strip() for f in sorted(findings, key=prob, reverse=True)[:n]]


MODALITY_CONTEXT = {"ecg": "ECG diagnosis", "xray": "chest X-ray", "skin": "skin lesion"}


def modality_search_queries(input_data: dict) -> dict:
    """
    Guideline search queries per modality, one per top finding of that model
    (e.g. {'ecg': ['Myocardial Infarction ECG diagnosis', 'Conduction Disturbance ECG diagnosis']}).
    Deterministic and needs no LLM call; it replaced an llama-3.1-8b-instant query extractor after Groq removed
    that model.
    """
    parts = input_data.get("modalities") if isinstance(input_data.get("modalities"), dict) else {
        input_data.get("modality", ""): input_data}
    queries = {}
    for name, data in parts.items():
        mapped = MODALITY_ALIASES.get(str(name).lower())
        if not mapped or not isinstance(data, dict):
            continue
        labels = _labels_for(data.get("prediction", {}) or {})
        if labels:
            queries[mapped] = [f"{label} {MODALITY_CONTEXT[mapped]}" for label in labels]
    return queries


# ---------------------------------------------------------------- later rounds: search for the open questions

_MODALITY_PREFIXES = (("ecg", "ecg"), ("x-ray", "xray"), ("xray", "xray"), ("chest", "xray"), ("skin", "skin"),
                      ("dermoscopy", "skin"))


def _question_modality(question: dict):
    """Guideline modality of an open question from its 'based_on' finding (None for blood counts)."""
    text = f"{question.get('based_on', '')} {question.get('challenge', '')}".lower()
    for prefix, modality in _MODALITY_PREFIXES:
        if text.startswith(prefix) or f"{prefix}:" in text:
            return modality
    return None


def _question_query(question: dict) -> str:
    """Search text for an open question: the finding it rests on plus the challenge itself."""
    finding = re.sub(r"^[A-Za-z -]+:\s*", "", question.get("based_on") or "")
    finding = re.sub(r"\(?\d+(\.\d+)?\s*%\)?", "", finding).strip()
    return f"{finding} {question.get('challenge', '')}".strip()[:300]


def question_context(vector_store, questions: list) -> str:
    """Passages for the questions the Moderator left open (round 2+), at most 2 per question."""
    blocks = []
    for q in questions:
        modality = _question_modality(q)
        query = _question_query(q)
        kept = _search(vector_store, query, 3, modality) if modality else []
        if kept:
            blocks.extend(_format_docs(kept[:2], 1200, label=modality))
        else:
            reason = "" if modality else " (the knowledge base has no blood-count guidelines)"
            blocks.append(f"[{(modality or 'labs').upper()}]: {NO_RELEVANT_PASSAGE} for open question "
                          f"{q['id']}{reason}.")
    return "\n\n".join(blocks)


def _merge_context(previous: str, new: str) -> str:
    """Round-1 passages plus round-2 passages that are not already in them."""
    if not previous or previous.startswith(RETRIEVAL_UNAVAILABLE):
        return new
    extra = [b for b in new.split("\n\n") if b.strip() and b.split("\n", 1)[-1][:200] not in previous]
    return "\n\n".join([previous] + extra)


def evidence_checker_node(state: DiagnosticState):
    print("\n--- Evidence-Checker (RAG) ---")
    current_round = state.get("current_round", 1)
    debate_history = state.get("debate_history", [])
    latest_arguments = "\n".join(debate_history[-2:]) if debate_history else ""
    input_data = state.get("input_data", {})
    questions = carried_questions(state.get("challenges")) if current_round > 1 else []
    previous_context = state.get("retrieved_context") or ""

    try:
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        vector_store = PineconeVectorStore(index=pc.Index(INDEX_NAME), embedding=get_embeddings())
        if questions:
            print(f"Open-question searches: {[_question_query(q) for q in questions]}")
            retrieved_context = _merge_context(previous_context, question_context(vector_store, questions))
        else:
            modalities = target_modalities(input_data)
            queries = modality_search_queries(input_data)
            fallback_query = " ".join(q for qs in queries.values() for q in qs) or "clinical diagnostic criteria"
            print(f"Guideline searches: {queries or fallback_query}")
            # Context is capped per modality to prevent token exhaustion
            retrieved_context = build_retrieved_context(vector_store, queries, fallback_query, modalities)
        if not retrieved_context.strip():
            retrieved_context = f"{RETRIEVAL_UNAVAILABLE}: no matching passages were found."
    except Exception as e:
        # Do not fail the case, but make the failure visible to the agent and in the report
        print(f"[Evidence-Checker] GUIDELINE RETRIEVAL FAILED: {e}")
        retrieved_context = previous_context or f"{RETRIEVAL_UNAVAILABLE}: {type(e).__name__}: {str(e)[:160]}"
    retrieval_ok = not retrieved_context.startswith(RETRIEVAL_UNAVAILABLE)

    if retrieval_ok:
        citation_rule = (
            "3. Cite ONLY the passages inside <context>, using their bracketed source and page exactly as written "
            "(e.g. [NICE NG12 (2015, updated 2026), 1.7 Skin cancers, p. 29]). Never name a guideline, society, "
            "year or page that does not appear in <context>. Put guideline wording in double quotes only when it is "
            "copied word for word from <context> and bears on that claim: the system checks every quote against the "
            "passages and for relevance to its claim, and a quote that is only about the topic is not support. "
            "A line "
            "saying no relevant passage was found means there is no guideline text for that modality. If no passage "
            "addresses a claim, write 'Not covered by retrieved guidelines' in the source column and judge it from "
            "general clinical knowledge.")
    else:
        citation_rule = (
            "3. Guideline retrieval FAILED for this case, so you have NO guideline text. Do not cite or name any "
            "guideline, society, year or page. Write 'None retrieved' in the source column, judge each claim from "
            "general clinical knowledge only, and say so in one sentence under the table.")
    focus = (f"1. This is round {current_round}. Verify the claims made about the open questions "
             f"({', '.join(q['id'] for q in questions)}), at most 3, starting each Claim cell with the question ID."
             if questions else "1. Select the TOP 3 most decisive clinical claims from the debate to verify.")

    system_prompt = f"""
    You are the Evidence-Checker in a Multidisciplinary Medical Team.
    Evaluate the clinical claims made by the Advocate and Skeptic against the retrieved medical context below.

    <context>
    {retrieved_context}
    </context>

    Instructions:
    {focus}
    2. Cross-reference each claim against the context and established clinical standards (Supported, Refuted, or Inconclusive / Not in Guidelines).
    {citation_rule}
    4. Keep evaluations concise and complete so the table closes properly without truncation.
    5. If a claim describes an image feature (ECG wave or lead, lesion border or pigment pattern, X-ray location)
       that the CNN models did not report, mark it "Unsupported by model output".

    {GROUNDING_RULE}

    Present your verification in a clean Markdown table (Claim | Origin | Evidence Assessment | Guideline Source | Key Takeaway).
    """
    response, model, tokens = invoke([SystemMessage(content=system_prompt), HumanMessage(content=latest_arguments)],
                                     temperature=0.1, max_tokens=2048)
    clean_text = clean_response(response.content)

    # Code check: are the quotes and cited sources really in the retrieved passages? (verification.py)
    # (earlier Evidence-Checker turns are left out, so a repeated invented quote does not count as debate text)
    debate_text = "\n".join(h for h in debate_history if not h.startswith("Evidence-Checker"))
    check = check_evidence(clean_text, retrieved_context if retrieval_ok else "",
                           debate_text + "\n" + format_patient_summary(input_data))
    check["round"] = current_round
    clean_text += "\n\n" + summary_line(check) + backup_note(model)

    print(clean_text)
    return {"debate_history": [f"Evidence-Checker: {clean_text}"], "retrieved_context": retrieved_context,
            "evidence_checks": [check], "llm_calls": [call_record("evidence", current_round, model, tokens)]}
