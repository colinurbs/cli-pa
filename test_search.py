from web_search import search_web

print("Testing web search...")
results = search_web("What is the top news story today?", max_results=3)
print("Results:")
print(results)
print("\n--- End of results ---")
