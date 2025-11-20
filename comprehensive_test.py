from chat_engine import ChatEngine

print("Initializing ChatEngine...")
engine = ChatEngine()

# Clear memory
from memory import clear_history
clear_history()

test_cases = [
    "Hello!",
    "How are you?",
    "What is 2+2?",
    "What is the weather in New York?",
    "Tell me a fun fact about Python programming"
]

for query in test_cases:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print('='*60)
    response = engine.chat(query)
    print(f"Response: {response}")
