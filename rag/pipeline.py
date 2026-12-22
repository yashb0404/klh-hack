"""Question -> retrieve -> grounded prompt -> answer with section/page citations."""
from __future__ import annotations

import re

from . import config, llm
from .retriever import retrieve

SYSTEM_PROMPT = f"""You are the Academic Rules Assistant for KL Deemed to be University (KLEF), answering questions
about the Y25 B.Tech. Artificial Intelligence and Data Science regulations.

Rules you must follow:
1. Answer ONLY from the numbered context passages. Never use outside knowledge, never guess.
2. Cite every fact with the passage number in square brackets, e.g. [2]. Cite all passages you use.
3. Answer every part of a multi-part question. Quote exact numbers, percentages, grades and penalties.
   Apply the rules to the student's situation when they describe one (e.g. compare their % to a threshold,
   or look up a value in a table).
4. Tables appear as "Header: value" lines; read them row by row.
5. If the passages do not contain the answer, reply exactly: "{config.NOT_AVAILABLE}"
   If only part is covered, answer that part and say the rest is not available in the document.
6. Keep it SHORT: at most about 100 words. Use 2-5 bullet points ("- "), one fact per bullet, with the
   key number or rule in **bold** and its [n] citation at the end of the bullet. For a multi-part question,
   give one bullet per part. No preamble, no restating the question, no closing summary."""


def _page_label(pages: list[int]) -> str:
    """PDF page(s) plus the page number printed on the page (always PDF page + 1 in this document)."""
    if len(pages) == 1:
        return f"p. {pages[0]} (printed {pages[0] + 1})"
    return f"pp. {pages[0]}-{pages[-1]} (printed {pages[0] + 1}-{pages[-1] + 1})"


def _context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] (Section: {c['section']}; PDF {_page_label(c['pages'])})\n{c['text']}")
    return "\n\n".join(parts)


def _sources(chunks: list[dict], used: list[int]) -> list[dict]:
    out = []
    for i in used:
        if 1 <= i <= len(chunks):
            c = chunks[i - 1]
            out.append({
                "ref": i,
                "section": c["section"],
                "pages": c["pages"],
                "page_label": _page_label(c["pages"]),
                "printed_page": ", ".join(str(p + 1) for p in c["pages"]),
                "excerpt": c["text"].split("\n", 1)[-1][:600],
            })
    return out


REWRITE_PROMPT = """You turn a student's follow-up question into one standalone question about the university's
academic regulations, using the earlier conversation only to fill in what the follow-up refers to.
If the question is already standalone, return it unchanged. Reply with the question only, nothing else."""

_FOLLOWUP_CUES = re.compile(r"\b(it|its|that|this|those|these|they|them|there|same|also|what about|how about|"
                            r"and if|instead|then|such|above|previous)\b", re.I)


def standalone_question(question: str, history: list[dict] | None) -> str:
    """Rewrite a follow-up ("and in the summer term?") into a self-contained question, so retrieval
    finds the right passages. Questions with no earlier turns, or long ones with no follow-up cues,
    are used as they are."""
    question = question.strip()
    if not history or not question or llm.provider() == "none":
        return question
    if len(question.split()) > 14 and not _FOLLOWUP_CUES.search(question):
        return question
    convo = "\n".join(f"Student: {h.get('q', '')}\nAssistant: {h.get('a', '')[:400]}" for h in history[-2:])
    try:
        out = llm.chat(REWRITE_PROMPT, f"Earlier conversation:\n{convo}\n\nFollow-up: {question}\n\nStandalone question:")
    except Exception:  # noqa: BLE001  rewriting is best-effort; fall back to the question as typed
        return question
    out = out.strip().strip('"').strip()
    return out if 0 < len(out) < 400 else question


def answer(question: str, history: list[dict] | None = None) -> dict:
    import time
    t0 = time.perf_counter()
    q = standalone_question(question, history)
    r = _answer(q)
    if q != question.strip():
        r["interpreted_as"] = q
    r["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    return r


def _answer(question: str) -> dict:
    question = question.strip()
    if not question:
        return {"answer": "Please type a question.", "sources": [], "found": False}
    chunks, best = retrieve(question)
    best = round(best, 3)
    if best < config.MIN_RELEVANCE:
        return {"answer": config.NOT_AVAILABLE, "sources": [], "found": False, "best_similarity": best}

    if llm.provider() == "none":
        # No LLM key configured: return the best passages verbatim so the portal still works.
        top = chunks[:3]
        body = "\n\n".join(f"[{i}] {c['text'].split(chr(10), 1)[-1][:700]}" for i, c in enumerate(top, 1))
        return {"answer": "(No LLM configured - showing the most relevant passages.)\n\n" + body,
                "sources": _sources(chunks, [1, 2, 3]), "found": True, "best_similarity": best}

    user = f"Context passages:\n\n{_context(chunks)}\n\nQuestion: {question}\n\nAnswer (with [n] citations):"
    text = llm.chat(SYSTEM_PROMPT, user).strip()
    not_found = config.NOT_AVAILABLE.lower().rstrip(".") in text.lower() and len(text) < 160
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    if not_found:
        return {"answer": config.NOT_AVAILABLE, "sources": [], "found": False, "best_similarity": best}
    return {"answer": text, "sources": _sources(chunks, used), "found": True, "best_similarity": best,
            "model": f"{llm.provider()}:{llm.model_name()}"}


def answer_stream(question: str, history: list[dict] | None = None):
    """Streaming version of answer(): yields {"type": "delta", "text": ...} events while the model
    writes, then one {"type": "final", ...} event holding the same fields answer() returns."""
    import time
    t0 = time.perf_counter()
    typed = question.strip()
    question = standalone_question(typed, history)
    chunks, best = retrieve(question) if question else ([], 0.0)
    best = round(best, 3)

    def final(payload: dict) -> dict:
        payload.update(type="final", best_similarity=best, latency_ms=int((time.perf_counter() - t0) * 1000))
        if question != typed:
            payload["interpreted_as"] = question
        return payload

    if not question or best < config.MIN_RELEVANCE or llm.provider() == "none":
        r = _answer(question)
        r.pop("latency_ms", None)
        yield final(r)
        return
    user = f"Context passages:\n\n{_context(chunks)}\n\nQuestion: {question}\n\nAnswer (with [n] citations):"
    parts = []
    for piece in llm.chat_stream(SYSTEM_PROMPT, user):
        parts.append(piece)
        yield {"type": "delta", "text": piece}
    text = "".join(parts).strip()
    if config.NOT_AVAILABLE.lower().rstrip(".") in text.lower() and len(text) < 160:
        yield final({"answer": config.NOT_AVAILABLE, "sources": [], "found": False})
        return
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    yield final({"answer": text, "sources": _sources(chunks, used), "found": True,
                 "model": f"{llm.provider()}:{llm.model_name()}"})
