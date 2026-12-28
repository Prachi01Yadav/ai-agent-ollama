"""
RAG Retrieval Evaluation Script

Measures how accurately ChromaDB retrieves the right knowledge base document
across all 7 company policy and engineering files using:
  - Hit@1: % of queries where the expected source is ranked #1
  - Hit@3: % of queries where the expected source appears in the top 3
  - MRR (Mean Reciprocal Rank): average of 1/rank for the first correct match
"""

from rag import search

# Ground-truth test set: (user question, expected source file)
TEST_CASES = [
    ("How many weeks of maternity leave do employees get?", "leave_policy.txt"),
    ("How many days of notice are required for earned leave?", "leave_policy.txt"),
    ("What is the health insurance sum insured per family?", "medical_policy.txt"),
    ("Can parents be added to medical insurance and who pays?", "medical_policy.txt"),
    ("What is the referral bonus for engineering roles?", "hiring_process.txt"),
    ("How many days after joining must background verification finish?", "hiring_process.txt"),
    ("What are the mandatory office days for hybrid work?", "hr_docs.txt"),
    ("What is the notice period during probation and after confirmation?", "hr_docs.txt"),
    ("What caused the Order API outage in March 2026?", "rca_docs.txt"),
    ("Why were 118 customers charged twice in June 2026?", "rca_docs.txt"),
    ("Which days do Kubernetes canary deployments go out?", "tech_docs.txt"),
    ("What is the API rate limit and JWT expiry for OrderFlow?", "tech_docs.txt"),
    ("What is the hotel limit per night in metro cities?", "travel_docs.txt"),
    ("Within how many days must travel expenses be submitted?", "travel_docs.txt"),
]


def evaluate(top_k=3):
    hit_at_1 = 0
    hit_at_k = 0
    reciprocal_ranks = []

    print(f"\nRunning RAG evaluation on {len(TEST_CASES)} queries (top_k={top_k})...\n")

    for i, (query, expected_source) in enumerate(TEST_CASES, start=1):
        results = search(query, top_k=top_k)
        sources = [r["source"] for r in results]

        rank = None
        for idx, src in enumerate(sources, start=1):
            if src == expected_source:
                rank = idx
                break

        if rank == 1:
            hit_at_1 += 1
        if rank is not None:
            hit_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
            status = f"PASS (rank #{rank})"
        else:
            reciprocal_ranks.append(0.0)
            status = f"FAIL (got {sources})"

        print(f"{i:2d}. [{status}] {query}")

    total = len(TEST_CASES)
    mrr = sum(reciprocal_ranks) / total

    print("\n--- Summary ---")
    print(f"Total Queries : {total}")
    print(f"Hit@1         : {hit_at_1}/{total} ({hit_at_1 / total * 100:.1f}%)")
    print(f"Hit@{top_k}         : {hit_at_k}/{total} ({hit_at_k / total * 100:.1f}%)")
    print(f"MRR           : {mrr:.3f}")


if __name__ == "__main__":
    evaluate(top_k=3)
