# Design note: chunking, retrieval and prompt

Live: https://klh-hack.vercel.app · Source: https://github.com/yashb0404/klh-hack

## 1. Reading the document and chunking
- **Parsing (PyMuPDF).** Text is read block by block with font metadata. Section headings in this PDF are orange-red (`#FF4500`), so each orange line starts a new section (43 sections, for example "Attendance requirements leading to promotion" and "Betterment"). Running headers, page numbers and bullet glyphs are dropped.
- **Vector tables** (PEOs, POs, the marks split on p. 12) come from `page.find_tables()`. Merged header cells are filled in, and each row becomes `Header: value; Header: value`, which embeddings and the LLM read reliably.
- **Image tables.** The absolute and relative grading tables (p. 15) and the degree-options table (p. 4) are images. OpenCV finds the ruled grid, and RapidOCR reads each cell separately. Single glyphs ("O", "P", "7") are tiled before recognition because the recogniser is unreliable on a lone character. The output was checked against the source images and matches exactly.
- **Chunks.** Paragraphs are packed into chunks of at most about 1,100 characters, with a 1-paragraph overlap. A chunk never crosses a section, and every chunk starts with `Section: <name>`. Each table is its own chunk together with its caption sentence. Result: 132 chunks, with section and page metadata.

## 2. Retrieval
- **Dense:** `BAAI/bge-small-en-v1.5` (384-d, normalised, with bge's query instruction prefix). The vectors are stored in a persistent **ChromaDB** collection with cosine distance.
- **Keyword:** BM25 over the same chunks, with light stemming ("hospitalised" matches "hospitalization") and short-form aliases ("sem" → semester, "exam" → examination).
- **Spelling:** misspelt query words are corrected against the document's own vocabulary ("minimun atendance" → "minimum attendance"). Only very close matches (similarity ≥ 0.85) are changed.
- **Fusion:** Reciprocal Rank Fusion (k=60) of the top 12 dense and top 12 BM25 results; the top 7 chunks go to the LLM. Multi-part questions usually need 2–3 sections, so 7 chunks is deliberate.
- **Follow-ups:** when a question depends on earlier turns ("and in the summer term?"), the LLM first rewrites it into a standalone question using the last two turns. The UI shows the rewritten question ("Read as: …").
- **Out-of-scope gate:** if the best dense similarity is below 0.55, the reply is "not available" without calling the LLM. Borderline questions pass the gate, and the prompt rule below catches them.
- **Deployed version (Vercel).** ChromaDB and PyTorch exceed Vercel's 250 MB function limit. So the same bge-small model runs as a quantized ONNX file (ONNX Runtime), and NumPy searches the chunk vectors exported from the index. Locally, `python app.py` uses ChromaDB directly. Both paths give the same top section on all 10 handout queries.

## 3. Prompt design
- **System prompt:** answer only from the numbered passages; cite every fact as `[n]`; answer every part of the question; quote exact numbers; apply the rules to the student's situation (78% against 85%/75%; 72% looked up in the grade table); read table rows as `Header: value`; reply exactly "The information is not available in the provided document" when the passages don't cover the question, and say which part is missing when only part is covered; at most about 100 words in 2–5 bullets.
- **Context format:** `[n] (Section: X; PDF p. N)` followed by the chunk text.
- **Citations:** the `[n]` markers are mapped back to each chunk's section and page. The UI lists only the sources actually cited, showing both the PDF page and the number printed on the page (always PDF + 1 in this document), with a link that opens the PDF at that page.
- **Model:** Claude Haiku 5.5, streamed, so text appears as it's generated (about 2–3 s per full answer).
- **No hard-coded answers:** every answer is generated at query time from retrieved text. The Evaluation page runs the handout queries live.

## 4. Results
All 10 handout queries are answered correctly with the right section and page. Out-of-scope probes (hostel fee, cricket, canteen, scholarship) all get "not available". Judge-style extras also pass: typos, mixed in-scope and out-of-scope questions, follow-ups, and "95% attendance marks" (correctly reported as not specified).
