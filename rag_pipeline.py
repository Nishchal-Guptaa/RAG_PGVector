# rag_pipeline.py
from typing import List, Dict
from retrieval import retrieve_products

def build_context(products: List[Dict]) -> str:
    lines = []
    for p in products:
        lines.append(
            f"Product {p['product_id']} ({p.get('variant_title') or 'N/A'}): {p['document_text']}"
        )
    return "\n\n".join(lines)

def rag_answer(user_query: str, llm_chat=None) -> str:
    products = retrieve_products(user_query, k=8)
    context = build_context(products)
    
    # TEST MODE: Print retrieval results even without LLM
    print(f"Retrieved {len(products)} products:")
    for i, p in enumerate(products[:3], 1):  # Top 3
        print(f"  {i}. {p['product_id']} ({p.get('variant_title')}) - similarity: {p['similarity']:.3f}")
    print(f"Context length: {len(context)} chars\n")
    
    if llm_chat is None:
        # Return raw context for testing
        return f"TEST MODE - Retrieved context:\n{context}"  # First 500 chars
    
    system_prompt = (
        "You are a shopping assistant. Use ONLY the provided product data to answer. "
        "If information is missing, say you don't know."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"PRODUCT DATA:\n{context}\n\nUSER QUESTION:\n{user_query}"},
    ]
    
    return llm_chat(messages)

if __name__ == "__main__":
    # Test retrieval without LLM
    result = rag_answer("blue men's shorts medium size under 40 dollars")
    print(result)
