from chat_engine import ChatEngine

print("Initializing ChatEngine (this triggers model download if needed)...")
engine = ChatEngine()
print("ChatEngine initialized.")

print("Testing simple query...")
response = engine.chat("Hello, are you working?")
print(f"Response: {response}")
print("Verification complete.")
