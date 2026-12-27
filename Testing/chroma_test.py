import chromadb

chroma=chromadb.Client()

zorvex_collection=chroma.create_collection(
    name="Zorvex_Technology"
)

zorvex_collection.add(
    ids=["c0","c1"],
    documents=[
        "Leave Policy - Maternity leave\nMaternity leave is 26 weeks of paid leave for the first two Children.",
        "Medical Policy - Maternity cover Hospitalisation for childbirth"
    ]
)

results = zorvex_collection.query(
    query_texts=["Maternity leave"],
    n_results=1
)
print(results)