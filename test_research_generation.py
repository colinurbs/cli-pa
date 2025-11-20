from chat_engine import ChatEngine

print("Loading engine...")
engine = ChatEngine()
researcher = engine.researcher

topic = "NFL Football New Rules"
context_text = """
[1] NFL owners approved a massive overhaul of kickoff rules for the 2024 season.
[2] The new rule is designed to increase return rates while reducing concussion risks.
[3] The "hip-drop tackle" has been banned.
[4] Teams can now have a third challenge if they get one of their first two correct.
"""
sources = ["http://nfl.com/rules"]

print("Testing report generation...")
full_output = ""
for chunk in researcher.write_report(topic, context_text, sources):
    print(chunk, end="", flush=True)
    full_output += chunk

print("\n\n--- Verification ---")
if "## Title" in full_output and "## Conclusion" in full_output:
    print("✅ Structure looks good.")
else:
    print("❌ Missing structure.")

if full_output.count("## Title") == 1:
    print("✅ No repeated Title.")
else:
    print(f"❌ Repeated Title found {full_output.count('## Title')} times.")

if full_output.count("## Conclusion") == 1:
    print("✅ No repeated Conclusion.")
else:
    print(f"❌ Repeated Conclusion found {full_output.count('## Conclusion')} times.")
