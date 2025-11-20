from chat_engine import ChatEngine
import sys

print("Testing Chat Stream...")

try:
    engine = ChatEngine()
    print("Engine loaded.")
    
    print("\n--- Streaming Response ---")
    response = ""
    for token in engine.chat_stream("what do you know about me"):
        print(token, end="", flush=True)
        response += token
    print("\n--------------------------")
    
    if len(response) > 10:
        print("✅ Test Passed: Response generated.")
    else:
        print("❌ Test Failed: Empty or short response.")

except Exception as e:
    print(f"\n❌ Test Failed with Error: {e}")
    import traceback
    traceback.print_exc()
