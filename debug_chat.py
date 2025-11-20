from chat_engine import ChatEngine

print("Initializing ChatEngine...")
engine = ChatEngine()

print("\n--- Test 1: Hello ---")
# We want to see exactly what the model returns
response = engine.chat("hello")
print(f"Raw Response: {response}")

print("\n--- Test 2: Search Query ---")
response = engine.chat("What is the top news story today?")
print(f"Raw Response: {response}")
