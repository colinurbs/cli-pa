from vector_memory import VectorMemory
import sys

print("Testing VectorMemory loading...")
try:
    vm = VectorMemory()
    # Trigger model load
    vm.add_memory("test memory")
    print("✅ VectorMemory loaded quietly.")
except Exception as e:
    print(f"❌ Error: {e}")
