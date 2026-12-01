import os
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from state import DiagnosticState, clean_response, GROUNDING_RULE
from rag_config import INDEX_NAME, RETRIEVAL_UNAVAILABLE, get_embeddings
from dotenv import load_dotenv

load_dotenv()

# CNN modality names -> Pinecone "modality" metadata values
MODALITY_ALIASES = {"ecg": "ecg", "xray": "xray", "chest_xray": "xray",
                    "dermoscopy": "skin", "skin_lesion": "skin", "skin": "skin"}
CONTEXT_CHAR_LIMIT = 1200          # single-modality context budget
MULTIMODAL_CHAR_PER_MODALITY = 700  # per-modality budget when several modalities are present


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


def _format_docs(docs, char_budget: int, label: str = None) -> list:
    """Formats retrieved chunks with source citations, capped at char_budget characters."""
    blocks, total = [], 0
    for d in docs:
        content = d.page_content.strip()
        if total + len(content) > char_budget:
            content = content[:max(0, char_budget - total)] + "..."
        doc_title = d.metadata.get("document_title", "WHO Clinical Guidelines")
        page_num = d.metadata.get("page_number", "N/A")
        prefix = f"{label.upper()} | " if label else ""
        blocks.append(f"[{prefix}{doc_title}, Page {page_num}]:\n{content}")
        total += len(content)
        if total >= char_budget:
            break
    return blocks


def build_retrieved_context(vector_store, queries: dict, fallback_query: str, modalities: list) -> str:
    """Retrieves guideline passages separately for each modality, each with its own search query."""
    if not modalities:
        docs = vector_store.as_retriever(search_kwargs={"k": 3}).invoke(fallback_query)
        return "\n\n".join(_format_docs(docs, CONTEXT_CHAR_LIMIT))
    single = len(modalities) == 1
    k = 3 if single else 2
    budget = CONTEXT_CHAR_LIMIT if single else MULTIMODAL_CHAR_PER_MODALITY
    blocks = []
    for modality in modalities:
        query = queries.get(modality) or fallback_query
        docs = vector_store.as_retriever(search_kwargs={"k": k, "filter": {"modality": modality}}).invoke(query)
        blocks.extend(_format_docs(docs, budget, label=None if single else modality))
    return "\n\n".join(blocks)


def _labels_for(pred: dict, n: int = 3) -> list:
    """Detected and watch-list labels of one model output, else its top findings (parentheses removed)."""
    findings = [f for f in (pred.get("findings") or []) if isinstance(f, dict) and f.get("label")]
    chosen = [f for f in findings if f.get("risk_tier") in ("detected", "watchlist")]
    if not chosen:
        chosen = sorted(findings, key=lambda f: f.get("calibrated_probability", f.get("probability", 0)) or 0,
                        reverse=True)
    labels = [f["label"].split("(")[0].strip() for f in chosen[:n]]
    if not labels and pred.get("primary_diagnosis"):
        labels = [str(pred["primary_diagnosis"]).split("(")[0].strip()]
    return labels


MODALITY_CONTEXT = {"ecg": "ECG diagnosis", "xray": "chest X-ray", "skin": "skin lesion"}


def modality_search_queries(input_data: dict) -> dict:
    """
    One guideline search query per modality, built from that model's own findings
    (e.g. 'Myocardial Infarction Conduction Disturbance ECG diagnosis'). Deterministic and needs no LLM call;
    it replaced an llama-3.1-8b-instant query extractor after Groq removed that model.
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
            queries[mapped] = " ".join(labels + [MODALITY_CONTEXT[mapped]])
    return queries


def evidence_checker_node(state: DiagnosticState):
    print("\n--- Evidence-Checker (RAG) ---")
    llm = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0.1, max_tokens=2048, max_retries=3,
                   reasoning_effort="low")
    
    debate_history = state.get("debate_history", [])
    latest_arguments = "\n".join(debate_history[-2:]) if debate_history else ""
    
    input_data = state.get("input_data", {})
    modalities = target_modalities(input_data)
    queries = modality_search_queries(input_data)
    fallback_query = " ".join(queries.values()) or "clinical diagnostic criteria"
    print(f"Guideline searches: {queries or fallback_query}")

    try:
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        vector_store = PineconeVectorStore(index=pc.Index(INDEX_NAME), embedding=get_embeddings())
        # Context is capped per modality to prevent token exhaustion
        retrieved_context = build_retrieved_context(vector_store, queries, fallback_query, modalities)
        if not retrieved_context.strip():
            retrieved_context = f"{RETRIEVAL_UNAVAILABLE}: no matching passages were found."
    except Exception as e:
        # Do not fail the case, but make the failure visible to the agent and in the report
        print(f"[Evidence-Checker] GUIDELINE RETRIEVAL FAILED: {e}")
        retrieved_context = f"{RETRIEVAL_UNAVAILABLE}: {type(e).__name__}: {str(e)[:160]}"
    retrieval_ok = not retrieved_context.startswith(RETRIEVAL_UNAVAILABLE)

    if retrieval_ok:
        citation_rule = (
            "3. Cite ONLY the passages inside <context>, using their bracketed source and page exactly as written "
            "(e.g. [WHO HEARTS CVD Management Package, Page 113]). Never name a guideline, society, year or page "
            "that does not appear in <context>. If no passage addresses a claim, write 'Not covered by retrieved "
            "guidelines' in the source column and judge it from general clinical knowledge.")
    else:
        citation_rule = (
            "3. Guideline retrieval FAILED for this case, so you have NO guideline text. Do not cite or name any "
            "guideline, society, year or page. Write 'None retrieved' in the source column, judge each claim from "
            "general clinical knowledge only, and say so in one sentence under the table.")

    system_prompt = f"""
    You are the Evidence-Checker in a Multidisciplinary Medical Team.
    Evaluate the clinical claims made by the Advocate and Skeptic against the retrieved medical context below.

    <context>
    {retrieved_context}
    </context>

    Instructions:
    1. Select the TOP 3 most decisive clinical claims from the debate to verify.
    2. Cross-reference each claim against the context and established clinical standards (Supported, Refuted, or Inconclusive / Not in Guidelines).
    {citation_rule}
    4. Keep evaluations concise and complete so the table closes properly without truncation.
    5. If a claim describes an image feature (ECG wave or lead, lesion border or pigment pattern, X-ray location)
       that the CNN models did not report, mark it "Unsupported by model output".

    {GROUNDING_RULE}

    Present your verification in a clean Markdown table (Claim | Origin | Evidence Assessment | Guideline Source | Key Takeaway).
    """
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=latest_arguments)])
    clean_text = clean_response(response.content)
    
    print(clean_text)
    return {"debate_history": [f"Evidence-Checker: {clean_text}"], "retrieved_context": retrieved_context}