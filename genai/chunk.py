from sentence_transformers import SentenceTransformer, util
from groq_api import phrasing_answer
internal_doc = """
# Z-Service Authentication Guide
To authenticate with the internal Z-Service, you must first generate an API key from the developer portal. 
Keys must be rotated every 90 days. If you experience a 405 error, it means your token has expired.
To rotate your key without downtime, generate a new key, update your environment variables, and restart the pods gracefully.

# Billing Service V2
The new billing service uses Stripe under the hood. All webhooks must be verified using the signing secret found in AWS Secrets Manager.
Do not log raw payload data in Datadog due to compliance rules.
"""

def chunk_document(doc):
    chunked = doc.split("# ")
    resulted_chunked_doc = []
    for chunk in chunked:
        stripped_chunk = chunk.strip()
        if stripped_chunk:
            resulted_chunked_doc.append(f"# {stripped_chunk}")
        
    return resulted_chunked_doc

chunks=chunk_document(internal_doc)

# for num, chunk in enumerate(chunks):
#     print(f"-----chunk {num} ------")
#     print(chunk)
#     print()

model = SentenceTransformer('all-MiniLM-L6-v2')

document_vectors = model.encode(chunks)
# print(document_vectors)
# print(f"Successfully encoded {len(document_vectors)} chunks.")
# print(f"Each chunk was converted into a list of {len(document_vectors[0])} numbers!")
question = "How do I fix a 405 error in the Z-Service?"
question_vector = model.encode(question)

# print(question_vector)
# print(f"Successfully encoded {len(question_vector)} chunks.")

similarity_scores = util.cos_sim(question_vector, document_vectors)[0]

# print("similarity score", similarity_scores)

best_match_index = similarity_scores.argmax().item()
best_score = similarity_scores[best_match_index].item()

# print("\n--- SEARCH RESULTS ---")
# print(f"Best Match Score: {best_score:.4f} (Cosine Similarity)")
# print(f"Winning Document:\n{chunks[best_match_index]}")

answer = phrasing_answer(question, chunks[best_match_index])
print("\n--- FINAL ANSWER ---")
print(answer)