HARD RETRIEVAL TEST (all products are fictional)

docs/                 4 Markdown files and 4 PDFs with bookmarks
hard_questions.json   17 questions, expected answers and the evidence each needs
hard_eval.py          scores plain vector search (python hard_eval.py)

A question passes only if EVERY evidence sentence is in the top k chunks.
The script uses its own chunking, so it does not test your rag.py.

SHOULD ANSWER "I DON'T KNOW"
- What does the VM-204 motor cost?
- At what temperature does the C2 close the vent again?
- How long does the C3 wait before opening the vent?
