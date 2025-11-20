from web_search import search_web
import sys

queries = [
    "voted against epstein release today", # Correct spelling
    "voted against epstain release today"  # Typo
]

for query in queries:
    print(f"\n\nTesting search for: '{query}'")
    results, sources = search_web(query, max_results=3)
    
    print(f"--- Results for '{query}' ---")
    # Print first 500 chars of results to verify content type
    print(results[:500]) 
    
    if "Definition" in results and "Merriam-Webster" in results:
        print("❌ Search returned dictionary definitions!")
    else:
        print("✅ Search returned relevant content (likely).")
