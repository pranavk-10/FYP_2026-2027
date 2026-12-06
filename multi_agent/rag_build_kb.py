"""Builds the guideline knowledge base v2 in Pinecone from the documents listed in rag_sources.json.

What changed from rag_setup.py (v1, index medical-knowledge-base-e5, kept untouched as a backup):
- One entry per source document instead of one merged WHO PDF, so every passage carries its own
  document title, citation and real page number (v1 cited pages of the merged file).
- Sources cover the model classes: ECG criteria (MI definition, AHA statements), chest X-ray terms and
  pleural/heart-failure guidance, skin cancer guidelines and dermoscopy references. The WHO skin-NTD,
  HEARTS, childhood-pneumonia (antibiotic treatment) and TB-screening documents are no longer ingested.
- Passages are ~1,100 characters, split inside a page or section, each prefixed with
  "[document | section/page]" so the embedding knows what the passage is about.
- StatPearls chapters skip their treatment sections, in line with the agents' no-treatment rule.

Usage (from the repository root):
    python multi_agent/rag_build_kb.py --dry-run            # extract + chunk, print stats, upload nothing
    python multi_agent/rag_build_kb.py                      # create medical-knowledge-base-v2 and upload
    python multi_agent/rag_build_kb.py --rebuild            # clear that index first (only that index)
    python multi_agent/rag_build_kb.py --only bad-ak-2017   # add one newly downloaded document

Rate limits (Pinecone Starter plan): about 5M embedding tokens per month per model (10M until
31 Dec 2026), 2,000 inference requests per minute, and multilingual-e5-large reads at most ~507 tokens per
passage. Uploads are paced to TOKENS_PER_MINUTE_BUDGET and retried on 429 errors.
"""
import argparse
import html
import json
import os
import re
import sys
import time
from html.parser import HTMLParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))

from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from rag_config import DIMENSION, get_embeddings  # noqa: E402

SOURCES_DIR = os.path.join(ROOT, "data", "rag_sources")
MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_sources.json")
DEFAULT_INDEX = "medical-knowledge-base-v2"
PROTECTED_INDEXES = {"medical-knowledge-base", "medical-knowledge-base-e5"}  # v1 backups, never modified here

CHUNK_SIZE = 1100           # characters; with the header stays under e5's ~507-token input limit
CHUNK_OVERLAP = 150
MIN_UNIT_CHARS = 120        # drop near-empty pages/sections (title pages, figure-only pages)
TOKENS_PER_MINUTE_BUDGET = 150_000
CHARS_PER_TOKEN = 3.5


def clean(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("­", "").replace("‑", "-").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # re-join words hyphenated at line ends
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- extractors: each returns [(location, section, text)]
def extract_pdf(src, path):
    import pymupdf
    doc = pymupdf.open(path)
    first, last = src.get("pages", [1, doc.page_count])
    units, started, finished = [], "start" not in src, False
    for pno in range(first, min(last, doc.page_count) + 1):
        text = clean(doc[pno - 1].get_text())
        for pat in src.get("strip", []):
            text = re.sub(pat, " ", text)
        if not started:
            i = text.find(src["start"])
            if i < 0:
                continue
            text, started = text[i:], True
        if "end" in src and src["end"] in text:
            text, finished = text[:text.find(src["end"])], True
        if len(text) >= MIN_UNIT_CHARS:
            units.append((f"p. {pno}", None, text))
        if finished:
            break
    return units


class _PmcParser(HTMLParser):
    """Collects (section heading, paragraph text) from a PMC article page; skips figures and tables."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.section, self.out, self.buf = None, [], None
        self.in_heading, self.heading_buf, self.skip_depth, self.stop = False, "", 0, False

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class") or ""
        if tag in ("figure", "table", "figcaption") or "fig" in cls.split():
            self.skip_depth += 1
        if tag == "h2" and "pmc_sec_title" in cls:
            self.in_heading, self.heading_buf = True, ""
        if tag == "p" and self.section and not self.skip_depth and not self.stop:
            self.buf = ""

    def handle_endtag(self, tag):
        if tag in ("figure", "table", "figcaption") and self.skip_depth:
            self.skip_depth -= 1
        if tag == "h2" and self.in_heading:
            self.in_heading = False
            title = clean(self.heading_buf)
            if title.lower().startswith(("references", "footnotes", "acknowledg", "disclosures")):
                self.stop = True
            self.section = title
        if tag == "p" and self.buf is not None:
            if self.buf.strip():
                self.out.append((self.section, clean(self.buf)))
            self.buf = None

    def handle_data(self, data):
        if self.in_heading:
            self.heading_buf += data
        elif self.buf is not None:
            self.buf += data


def extract_pmc_html(src, path):
    p = _PmcParser()
    p.feed(open(path, encoding="utf-8", errors="replace").read())
    merged = {}
    for section, text in p.out:
        merged.setdefault(section, []).append(text)
    return [(f"section: {s}", s, " ".join(t)) for s, t in merged.items()
            if s and s.lower() not in ("abstract",) and len(" ".join(t)) >= MIN_UNIT_CHARS]


def extract_statpearls(path, skip_sections):
    data = open(path, encoding="utf-8").read()
    body = data[data.find("<sec"):]
    units, section = [], None
    for m in re.finditer(r"<sec\b[^>]*>\s*<title>(.*?)</title>|<p\b[^>]*>(.*?)</p>", body, re.S):
        if m.group(1) is not None:
            section = clean(re.sub(r"<[^>]+>", " ", m.group(1)))
            continue
        if section is None or section in skip_sections:
            continue
        text = clean(re.sub(r"<[^>]+>", " ", m.group(2)))
        if units and units[-1][1] == section:
            units[-1] = (units[-1][0], section, units[-1][2] + " " + text)
        else:
            units.append((f"section: {section}", section, text))
    return [u for u in units if len(u[2]) >= MIN_UNIT_CHARS]


# ---------------------------------------------------------------- build documents
def load_units():
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    items, missing = [], []
    for src in manifest["sources"]:
        path = os.path.normpath(os.path.join(SOURCES_DIR, src["file"]))
        if not os.path.exists(path):
            missing.append(src)
            continue
        units = extract_pdf(src, path) if src["type"] == "pdf" else extract_pmc_html(src, path)
        meta = {k: src[k] for k in ("title", "citation", "publisher", "year", "modality", "official", "url", "licence")}
        items.append((src["id"], meta, units))

    sp = manifest["statpearls"]
    sp_dir = os.path.join(SOURCES_DIR, "statpearls")
    found = {}
    for fn in sorted(os.listdir(sp_dir)) if os.path.isdir(sp_dir) else []:
        if fn.endswith(".nxml"):
            data = open(os.path.join(sp_dir, fn), encoding="utf-8").read()
            m = re.search(r"<book-part-meta>.*?<title[^>]*>(.*?)</title>", data, re.S)
            title = clean(re.sub(r"<[^>]+>", " ", m.group(1))) if m else ""
            if title in sp["chapters"]:
                found[title] = fn
    for title, modality in sp["chapters"].items():
        if title not in found:
            missing.append({"id": f"statpearls:{title}", "title": title, "status": "not in archive"})
            continue
        units = extract_statpearls(os.path.join(sp_dir, found[title]), set(sp["skip_sections"]))
        meta = {"title": f"StatPearls: {title}", "citation": f"StatPearls (Internet): {title}. NCBI Bookshelf",
                "publisher": sp["publisher"], "year": 2025, "modality": modality, "official": False,
                "url": "https://www.ncbi.nlm.nih.gov/books/NBK430685/", "licence": sp["licence"]}
        items.append(("statpearls-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40], meta, units))
    return items, missing


def is_boilerplate(text: str) -> bool:
    """Reference lists, author affiliations and licence/disclosure blocks: no clinical content."""
    low = text.lower()
    years = len(re.findall(r"\b(?:19|20)\d{2}\s*[;:]", text))           # '2019;6:180' style citations
    if years >= 4 or low.count("doi") >= 3 or low.count("et al") >= 4 or low.count("pubmed") >= 2:
        return True
    if low.count("department of") + low.count("university") + low.count("hospital") >= 5:
        return True
    if "©" in text and ("doi" in low or "available at" in low or "published by" in low):   # copyright/DOI blocks
        return True
    return any(k in low for k in ("conflict of interest", "creative commons attribution", "all rights reserved",
                                  "author contributions", "funding this", "reprints:"))


def build_chunks(items):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
                                              keep_separator="end")
    docs = []
    for source_id, meta, units in items:
        n = 0
        for location, section, text in units:
            for piece in splitter.split_text(text):
                piece = piece.strip()
                if len(piece) < 80 or is_boilerplate(piece):
                    continue
                header = f"[{meta['title']} | {section or location}]"
                md = dict(meta)
                md.update({"source_id": source_id, "document_title": meta["title"], "location": location,
                           "chunk": n})
                if location.startswith("p. "):
                    md["page_number"] = int(location[3:])
                if section:
                    md["section"] = section
                docs.append(Document(page_content=f"{header}\n{piece}", metadata=md))
                n += 1
    return docs


def upload(docs, index_name, rebuild, batch_size=64, append=False):
    from pinecone import Pinecone, ServerlessSpec
    from langchain_pinecone import PineconeVectorStore

    if index_name in PROTECTED_INDEXES:
        raise SystemExit(f"'{index_name}' is a v1 backup index and is never modified by this script.")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if index_name not in [i.name for i in pc.list_indexes()]:
        print(f"Creating index '{index_name}' (dimension {DIMENSION}, cosine)...")
        pc.create_index(name=index_name, dimension=DIMENSION, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
    else:
        count = pc.Index(index_name).describe_index_stats().get("total_vector_count", 0)
        if count and not (rebuild or append):
            raise SystemExit(f"Index '{index_name}' already holds {count} vectors. Use --rebuild to replace them, "
                             "or --only <source ids> to add documents.")
        if count and rebuild:
            print(f"Clearing {count} vectors from '{index_name}' (--rebuild)...")
            pc.Index(index_name).delete(delete_all=True)
            time.sleep(5)

    store = PineconeVectorStore(index=pc.Index(index_name), embedding=get_embeddings())
    total_tokens = 0
    for b, i in enumerate(range(0, len(docs), batch_size), start=1):
        batch = docs[i:i + batch_size]
        ids = [f"{d.metadata['source_id']}-{d.metadata['chunk']}" for d in batch]
        started = time.time()
        for attempt in range(5):
            try:
                store.add_documents(batch, ids=ids)
                break
            except Exception as e:  # rate limit: wait and retry
                if attempt == 4 or ("429" not in str(e) and "rate" not in str(e).lower()):
                    raise
                print(f"  rate limited, waiting {20 * (attempt + 1)} s")
                time.sleep(20 * (attempt + 1))
        tokens = sum(len(d.page_content) for d in batch) / CHARS_PER_TOKEN
        total_tokens += tokens
        print(f"  batch {b}/{(len(docs) + batch_size - 1) // batch_size}: {len(batch)} passages, ~{int(tokens):,} tokens")
        time.sleep(max(0.0, 60 * tokens / TOKENS_PER_MINUTE_BUDGET - (time.time() - started)))
    time.sleep(5)
    final = pc.Index(index_name).describe_index_stats().get("total_vector_count", 0)
    expected = f"{len(docs)} uploaded now" if append else f"expected {len(docs)}"
    print(f"Done: '{index_name}' holds {final} vectors ({expected}); ~{int(total_tokens):,} embedding tokens used.")


def main():
    parser = argparse.ArgumentParser(description="Build the guideline knowledge base v2.")
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--rebuild", action="store_true", help="clear this (non-backup) index before uploading")
    parser.add_argument("--dry-run", action="store_true", help="extract and chunk only; upload nothing")
    parser.add_argument("--only", default=None,
                        help="comma-separated source ids to add to an existing index (e.g. bad-ak-2017); "
                             "re-running a source overwrites its own passages, nothing else changes")
    args = parser.parse_args()

    items, missing = load_units()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        items = [it for it in items if it[0] in wanted]
        if not items:
            raise SystemExit(f"None of {sorted(wanted)} found among the available sources.")
    docs = build_chunks(items)
    report = {"index": args.index, "passages": len(docs), "sources": [], "missing": missing}
    for source_id, meta, units in items:
        n = sum(1 for d in docs if d.metadata["source_id"] == source_id)
        report["sources"].append({"id": source_id, "modality": meta["modality"], "official": meta["official"],
                                  "units": len(units), "passages": n})
    by_mod = {}
    for d in docs:
        by_mod[d.metadata["modality"]] = by_mod.get(d.metadata["modality"], 0) + 1
    est_tokens = int(sum(len(d.page_content) for d in docs) / CHARS_PER_TOKEN)
    longest = max(len(d.page_content) for d in docs)
    report.update({"passages_by_modality": by_mod, "estimated_embedding_tokens": est_tokens,
                   "longest_passage_chars": longest})

    for s in report["sources"]:
        print(f"  {s['modality']:4} {'official ' if s['official'] else 'reference'} {s['passages']:4} passages  {s['id']}")
    print(f"Passages: {len(docs)}  by modality: {by_mod}  ~{est_tokens:,} embedding tokens  longest {longest} chars")
    for m in missing:
        print(f"  MISSING ({m.get('status', 'file not found')}): {m['id']}  {m.get('url', '')}")
    if not args.only:   # the report describes a full build
        out = os.path.join(ROOT, "evaluation", "results", "kb_v2_build_report.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    if not args.dry_run:
        upload(docs, args.index, args.rebuild, append=bool(args.only))


if __name__ == "__main__":
    main()
