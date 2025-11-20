from typing import List, Dict
from llama_cpp import Llama
from web_search import search_web
import re

class DeepResearcher:
    def __init__(self, llm: Llama):
        self.llm = llm

    def generate_research_plan(self, topic: str) -> List[str]:
        """Generate 3-5 distinct search queries to cover the topic comprehensively."""
        prompt = f"""You are a research planning assistant.
Topic: {topic}

Generate 4 distinct, specific web search queries to research this topic thoroughly.
Cover different aspects (history, current state, technical details, controversies/opinions).
Output ONLY the queries, one per line. Do not number them.

Queries:"""
        
        response = self.llm.create_completion(
            prompt=prompt,
            max_tokens=100,
            temperature=0.7,
            stop=["\n\n"]
        )
        
        text = response['choices'][0]['text'].strip()
        queries = [q.strip().lstrip('- ').lstrip('1234. ') for q in text.split('\n') if q.strip()]
        return queries[:5]  # Limit to 5

    def research_and_report(self, topic: str, callback=None) -> str:
        """
        Perform deep research and generate a report.
        callback: function(str) to stream status updates
        """
        if callback: callback(f"Creating research plan for: {topic}...")
        
        # 1. Generate Plan
        queries = self.generate_research_plan(topic)
        if not queries:
            queries = [topic, f"{topic} details", f"{topic} latest news"]
            
        if callback: callback(f"Generated {len(queries)} search queries:\n" + "\n".join([f"- {q}" for q in queries]))

        # 2. Execute Searches
        all_context = []
        all_sources = []
        
        for i, query in enumerate(queries, 1):
            if callback: callback(f"Searching ({i}/{len(queries)}): {query}...")
            results, sources = search_web(query, max_results=3)
            all_context.append(f"=== Results for '{query}' ===\n{results}\n")
            all_sources.extend(sources)

        # 3. Synthesize Report
        yield "\nSynthesizing final report...\n"
        
        context_text = "\n".join(all_context)
        for chunk in self.write_report(topic, context_text, all_sources):
            yield chunk

    def write_report(self, topic, context_text, all_sources):
        """Generates the final report based on context."""
        prompt = f"""You are an expert researcher and technical writer.
Write a SINGLE, detailed, comprehensive report on the following topic based ONLY on the provided research notes.

Topic: {topic}

Research Notes:
{context_text}

Instructions:
1. Start immediately with the Title (## Title).
2. Follow with:
   - ## Introduction
   - ## Key Findings
   - ## Detailed Analysis
   - ## Conclusion
3. Use Markdown formatting (**bold**, lists).
4. CITE your sources using [1], [2] notation in the text.
5. DO NOT write a "References" section at the end (I will add it automatically).
6. DO NOT write a summary or abstract before the report.
7. DO NOT repeat the report or start over. Write it ONCE.

Report:"""

        # Stream the report generation with programmatic cutoff
        full_report = ""
        
        for chunk in self.llm.create_completion(
            prompt=prompt,
            max_tokens=2000,
            temperature=0.6,
            stream=True,
            stop=["\nReferences", "\nSources", "## References", "## Sources"] # Stop model from writing its own refs
        ):
            text = chunk['choices'][0]['text']
            full_report += text
            
            # Safety check: Detect repetitions by counting occurrences
            # We check for > 1 occurrence of standard headers
            # Relaxed: Only check Title and Conclusion to avoid false positives on similar headers
            headers_to_check = ["## Title", "## Conclusion"]
            
            stop_generation = False
            for header in headers_to_check:
                if full_report.count(header) > 1:
                    print(f"[Deep Research] Stopping due to repeated header: {header}")
                    stop_generation = True
                    break
            
            if stop_generation:
                break
            
            # Safety check: If we detect a separator line that implies a restart
            if "───" in text or "___" in text:
                 if len(full_report) > 500: # Only if we already have substantial content
                     print("[Deep Research] Stopping due to separator line.")
                     break

            yield text

        # Clean up the report if it has a trailing restart
        if full_report.count("## Title") > 1:
            parts = full_report.split("## Title")
            # Reconstruct only the first report
            # parts[0] is empty or pre-text, parts[1] is the first report
            full_report = "## Title" + parts[1]
            # We might have yielded too much, but the UI will just show the final state if we were buffering.
            # Since we are streaming to UI, we can't "un-yield". 
            # But the break above should catch it early enough in most cases.
            
        # Append sources
        unique_sources = sorted(list(set(all_sources)))
        if unique_sources:
            sources_text = "\n\n## References\n"
            for i, url in enumerate(unique_sources, 1):
                sources_text += f"{i}. {url}\n"
            yield sources_text
