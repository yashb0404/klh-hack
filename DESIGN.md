# Design note: chunking, retrieval and prompt

## 1. Document reading and chunking
- **Parsing (PyMuPDF).** Text is read block by block with font metadata. Section headings in this PDF are set in orange-red (`#FF4500`), so each orange line starts a new section (43 sections, for example "Attendance requirements leading to promotion" and "Betterment"). The running header, footer and page-number lines (7 pt) and bullet glyphs are dropped.
- **Vector tables** (PEOs, POs, the marks split on p. 12) are found with `page.find_tables()`. Merged header cells are forward-filled, and each row is written as `Header: value; Header: value`. A row then reads as a full sentence, for example "Semester-In Evaluation (A): 60; Sem End Examination (B): 40; Minimum requirement for pass (A+B): 40". Embeddings and the LLM both handle this form better than a raw grid.
- **Image tables.** The absolute and relative grading tables on p. 15 and the degree-options table on p. 4 are images. The pipeline finds the table's ruled lines with OpenCV morphology, crops each cell, and reads it with RapidOCR. Cells with one glyph ("O", "P", "7") are tiled 3 times before recognition, because the recogniser is unreliable on a lone character. This was checked by hand against the source images and the tables are reproduced exactly.
- **Chunks.** Paragraphs are packed into chunks of at most about 1,100 characters, with a 1-paragraph overlap. A chunk never crosses a section boundary, and every chunk starts with `Section: <name>`. A table is always a chunk of its own, together with its caption sentence (for example "(i) Absolute Grading: …"), so it is never split. Metadata: section, page list, has_table. The result is 132 chunks.

## 2. Retrieval
- **Dense:** `BAAI/bge-small-en-v1.5` vectors (normalised, cosine) in a persistent **ChromaDB** collection. Queries get bge's instruction prefix ("Represent this sentence for searching relevant passages: ").
- **Sparse:** in-memory BM25 over the same chunks. It catches exact terms such as "betterment", "impersonation", "condonation" and "72%".
- **Fusion:** Reciprocal Rank Fusion (k=60) of the top 12 dense and top 12 BM25 results. The top 7 chunks go to the LLM. Multi-part questions usually need 2–3 sections (for example the attendance rule, condonation and attendance marks), so 7 chunks is deliberate.
- **Out-of-scope gate:** if the best dense similarity is below 0.55, the system answers "not available" without calling the LLM. In-scope test queries score 0.71–0.89; off-topic ones (hostel fee, cricket) score 0.46–0.54. Borderline questions pass the gate, and the prompt rules below catch them.

## 3. Prompt design
- **System prompt:** answer only from the numbered passages; cite every fact as `[n]`; answer every sub-question; quote exact numbers; apply rules to the student's own situation (for example compare 78% with the 85% and 75% thresholds, or look 72% up in the grade table); read table rows as `Header: value`; if the passages don't cover the question, reply exactly "The information is not available in the provided document"; if they cover only part, say which part is missing.
- **Context format:** `[n] (Section: X; PDF p. N)` followed by the chunk text, so the model sees where each passage comes from.
- **Citations shown in the UI:** the `[n]` markers in the answer are parsed and mapped back to the chunks' section name and page numbers. The UI shows only the sources actually cited, each with an excerpt and a link that opens the PDF at that page. Temperature is 0 for repeatable answers.
- **No hard-coded answers:** every answer is generated at query time from retrieved text.
