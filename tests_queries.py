"""The 10 handout queries plus out-of-scope probes. Run: python tests_queries.py [--retrieval]"""
QUERIES = [
    "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
    "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
    "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
    "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
    "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
    "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
    "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
    "What is the difference between a Minor degree and a Double Major in additional credits required?",
    "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
    "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
]
OUT_OF_SCOPE = [
    "What is the hostel fee per year?",
    "Who won the cricket world cup in 2011?",
    "What is the canteen timing on Sundays?",
    "How do I apply for a scholarship?",
]

if __name__ == "__main__":
    import sys
    from rag.embeddings import _model
    _model()
    if "--retrieval" in sys.argv:
        from rag.retriever import retrieve
        for q in QUERIES + OUT_OF_SCOPE:
            ch, best = retrieve(q)
            print(f"\n{best:.3f} | {q}")
            for c in ch[:5]:
                print(f"   {c['dense_sim']:.3f} {c['section'][:45]:45s} {c['pages']}")
    else:
        from rag.pipeline import answer
        for i, q in enumerate(QUERIES + OUT_OF_SCOPE, 1):
            r = answer(q)
            print(f"\n=== Q{i}: {q}\n{r['answer']}")
            for s in r["sources"]:
                print(f"   -> [{s['ref']}] {s['section']} ({s['page_label']})")
