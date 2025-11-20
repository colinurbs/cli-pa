from deep_research import DeepResearcher
from config_loader import Config
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from web_search import search_web
from suppress_output import suppress_stdout_stderr
import re

from vector_memory import VectorMemory

class ChatEngine:
    def __init__(self, config_file='config.ini'):
        self.config = Config(config_file)
        
        # Load config
        REPO_ID = self.config.get('model', 'repo_id')
        FILENAME = self.config.get('model', 'filename')
        self.context_size = self.config.getint('model', 'context_size')
        self.temperature = self.config.getfloat('model', 'temperature')
        self.max_tokens = self.config.getint('model', 'max_tokens')
        self.max_history = self.config.getint('memory', 'max_history')
        self.auto_summarize = self.config.getboolean('memory', 'auto_summarize')
        self.summary_threshold = self.config.getint('memory', 'summary_threshold')
        
        print(f"Loading model {REPO_ID}...")
        try:
            model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
            with suppress_stdout_stderr():
                self.llm = Llama(
                    model_path=model_path, 
                    n_ctx=self.context_size, 
                    n_gpu_layers=-1, 
                    verbose=False
                )
            print("Model loaded.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
        
        self.last_token_count = 0
        self.last_generation_time = 0.0
        self.researcher = DeepResearcher(self.llm)
        self.long_term_memory = VectorMemory(config_file)

    def _decide_search(self, user_query: str) -> tuple[bool, str]:
        """Ask the model if it should search the web."""
        
        query_lower = user_query.lower()
        
        # Don't search for questions about our conversation
        conversation_keywords = ['previous conversation', 'last conversation', 'earlier', 'you told me', 'you said', 'what did i ask', 'what did we talk about', 'our conversation', 'conversation history']
        if any(keyword in query_lower for keyword in conversation_keywords):
            return False, ""
        
        # Pre-check: if query has obvious search triggers, search immediately
        search_triggers = [
            'today', 'tonight', 'yesterday', 'last night', 'this week', 'this month',
            'current', 'currently', 'right now', 'recent', 'latest', 'breaking',
            'news', 'weather', 'temperature', 'forecast',
            'game', 'score', 'match', 'won', 'lost',
            'stock', 'price', 'vote', 'election', 'meeting',
            'happening', 'just happened', 'announced',
            # Explicit search requests
            'search', 'look up', 'find out', 'check', 'web search', 'google',
            'research', 'investigate', 'verify', 'look at', 'see', 'visit',
            # Platforms that imply external lookup
            'github', 'repo', 'repository', 'twitter', 'x.com', 'reddit', 'linkedin',
            # Corrections / Challenges (Re-verify info)
            'not true', 'false', 'wrong', 'incorrect', 'mistake', 'lying', 'hallucinating'
        ]
        
        if any(trigger in query_lower for trigger in search_triggers):
            # Ask LLM to generate a clean search query
            query_prompt = f"""User question: "{user_query}"
Task: Convert this into a simple, effective web search query.
- Correct any spelling errors.
- Remove conversational filler.
- Focus on the key entities and action.
- Keep it under 6 words.

Query:"""
            
            with suppress_stdout_stderr():
                response = self.llm.create_completion(
                    prompt=query_prompt,
                    max_tokens=20,
                    temperature=0.1,
                    stop=["\n"]
                )
            
            search_query = response['choices'][0]['text'].strip()
            return True, search_query
        
        # If no obvious triggers, ask the LLM to decide
        decision_prompt = f"""You are a helpful assistant. Decide if you need to search the web.

Question: {user_query}

IMPORTANT: Search if:
- The question is about current/recent WORLD events, news, or real-time information
- The information could have changed since your training (games, products, people's activities)
- You're uncertain or could give outdated information
- The user is CORRECTING you or challenging a previous answer (verify the facts)
- The user mentions a specific website, repo, or external source

DO NOT search if:
- Question is about our conversation history (you have that in memory)
- Question is about math, coding, or timeless facts
- Question is asking about what you can do

Respond with ONLY:
SEARCH: <SHORT search query>  (if you need to search - KEEP IT SHORT, 3-5 words max)
ANSWER  (if you can answer from memory or general knowledge)

Response:"""

        with suppress_stdout_stderr():
            response = self.llm.create_completion(
                prompt=decision_prompt,
                max_tokens=50,
                temperature=0.1,
                stop=["\n"]
            )
        
        answer = response['choices'][0]['text'].strip()
        
        if answer.startswith("SEARCH:"):
            query = answer.replace("SEARCH:", "").strip()
            # Clean up overly verbose queries
            if len(query) > 100:
                query = query.split('.')[0][:50].strip()
            return True, query
        
        return False, ""

    def get_token_usage(self):
        """Return approximate token usage info."""
        tps = 0.0
        if self.last_generation_time > 0:
            tps = self.last_token_count / self.last_generation_time
            
        return {
            'last_response_tokens': self.last_token_count,
            'tokens_per_second': round(tps, 2),
            'context_size': self.context_size,
            'messages_in_memory': self.long_term_memory.get_memory_count()
        }

    def chat(self, user_input: str) -> str:
        """Non-streaming chat - returns complete response."""
        result = ""
        for chunk in self.chat_stream(user_input):
            result += chunk
        return result
    
    def chat_stream(self, user_input: str):
        """
        ReAct (Reasoning + Acting) Chat Loop.
        Allows the model to Think -> Act (Search) -> Observe -> Answer.
        """
        # 1. Add user message to memory (Vector Memory now handles everything)
        self.long_term_memory.add_memory(user_input, metadata={'role': 'user'})
        
        # 2. Retrieve history (Short-term context)
        history = self.long_term_memory.get_recent(limit=self.max_history)
        
        # 4. Recall Long-Term Memory
        relevant_memories = self.long_term_memory.search(user_input, limit=2)
        memory_context = ""
        if relevant_memories:
            memory_context = "\n\nRelevant Past Memories:\n"
            for mem in relevant_memories:
                memory_context += f"- {mem['content']}\n"
            print(f"[System] Recalled {len(relevant_memories)} memories")

        # 4.5 Auto-Search (Heuristic)
        should_search, search_query = self._decide_search(user_input)
        search_context = ""
        if should_search:
            # Clean query further
            search_query = search_query.replace("?", "").strip()
            
            print(f"[System] Auto-searching for '{search_query}'")
            yield f"\n*[Searching: {search_query}...]*\n"
            results, sources = search_web(search_query, max_results=3)
            
            # Stronger instruction to use the results
            search_context = f"""
### CONTEXT FROM WEB SEARCH:
{results}

### INSTRUCTION:
The above information was just retrieved for you. 
1. Answer the user's question using ONLY this information.
2. DO NOT search again.
3. If the answer is not in the results, say "I couldn't find the specific details in the search results."
"""

        # 5. Construct ReAct Prompt
        system_prompt = f"""You are a helpful AI assistant with access to a web search tool and long-term memory.

TOOLS:
- web_search(query): Search the internet for information.

FORMAT:
To use a tool, you MUST use the following format immediately:
Thought: [Your reasoning]
Action: web_search("your query")
Observation: [The result will be placed here]

When you have enough information to answer, use:
Final Answer: [Your response to the user]

IMPORTANT:
- If you need to search, START DIRECTLY with "Thought:". 
- DO NOT write "I will search for..." or "To find out...".
- DO NOT write any preamble.
- If you can answer directly, just write the answer.
{memory_context}
{search_context}
"""
        
        # Convert history to string for the completion prompt (ReAct works better with raw text completion than chat template for small models)
        conversation_text = f"{system_prompt}\n\nConversation History:\n"
        for msg in history[:-1]: # Exclude current user msg as we add it below
            role = "User" if msg['role'] == 'user' else "Assistant"
            conversation_text += f"{role}: {msg['content']}\n"
        
        conversation_text += f"User: {user_input}\nAssistant:"
        
        # ReAct Loop (Max 5 steps)
        max_steps = 5
        current_prompt = conversation_text
        self.last_token_count = 0
        final_response = ""
        import time
        start_time = time.time()
        
        for step in range(max_steps):
            # ... (loop content) ...
            # (Keep existing loop logic)
            # Generate until we hit an Action or End
            output_buffer = ""
            stop_sequences = ["Observation:", "User:", "\nUser", "Direct response:"]
            
            # We need to stream to detect "Action:" on the fly
            with suppress_stdout_stderr():
                stream = self.llm.create_completion(
                    prompt=current_prompt,
                    max_tokens=300,
                    temperature=0.7,
                    stop=stop_sequences,
                    repeat_penalty=1.1,
                    stream=True
                )
            
            buffer = ""
            full_response = "" 
            is_direct_response = False
            action_detected = False
            
            for chunk in stream:
                content = chunk['choices'][0]['text']
                if not content: continue
                
                self.last_token_count += 1
                
                # Always accumulate to full_response for ReAct logic
                # But buffer is used for the *current* chunking/detection
                buffer += content
                
                # Check for Action
                if "Action:" in buffer:
                    action_detected = True
                
                # Optimistic Streaming:
                if not is_direct_response:
                    if buffer.strip().startswith("Thought:"):
                        pass
                    elif "Action:" in buffer:
                        pass
                    elif len(buffer) > 50: 
                        is_direct_response = True
                        yield buffer 
                        full_response += buffer
                        buffer = "" 
                else:
                    yield content
                    full_response += content
                    buffer = "" # Clear buffer as we've yielded it

            # If we finished the loop and still have content in buffer (e.g. short response or Thought)
            if buffer:
                full_response += buffer
                if is_direct_response:
                     yield buffer
            
            output_buffer = full_response


            # Process the buffer
            # print(f"[ReAct Step {step+1}] Buffer: {output_buffer.strip()}")
            
            if "Final Answer:" in output_buffer:
                final_content = output_buffer.split("Final Answer:")[-1]
                yield final_content
                final_response += final_content
                
                # Save assistant response to memory
                self.long_term_memory.add_memory(final_content.strip(), metadata={'role': 'assistant'})
                self.last_generation_time = time.time() - start_time
                return

            # Check for Action
            if "Action: web_search" in output_buffer:
                # Extract query
                try:
                    # Regex to find content inside quotes or parentheses
                    match = re.search(r'web_search\("([^"]+)"\)', output_buffer) or re.search(r"web_search\('([^']+)'\)", output_buffer)
                    if match:
                        query = match.group(1)
                        print(f"[System] ReAct Action: Searching for '{query}'")
                        yield f"\n*[Searching: {query}...]*\n"
                        
                        results, sources = search_web(query, max_results=3)
                        
                        observation = f"\nObservation: {results}\n"
                        current_prompt += output_buffer + observation
                        
                        # Add sources to memory for final citation
                        # (Simplification: just append to context)
                        continue
                    else:
                        print("[System] Failed to parse action query.")
                except Exception as e:
                    print(f"[System] Action execution error: {e}")
            
            # If no action and no final answer, assume the model just answered directly
            if not action_detected:
                # It's a direct answer
                # Clean up "Thought:" if present
                clean_response = output_buffer.replace("Thought:", "").strip()
                
                # If we haven't streamed it yet (e.g. it was short and caught in buffer), yield it now
                if not is_direct_response:
                    yield clean_response
                
                final_response += clean_response
                
                # Save assistant response to memory
                self.long_term_memory.add_memory(clean_response, metadata={'role': 'assistant'})
                self.last_generation_time = time.time() - start_time
                return
                
        # If loop finishes without Final Answer, force one
        yield "\n[System] ReAct loop limit reached. Generating summary...\n"
        
        # Force a final answer based on what we have
        force_prompt = current_prompt + "\nThought: I have gathered enough information. I will now provide the final answer.\nFinal Answer:"
        
        with suppress_stdout_stderr():
            final_stream = self.llm.create_completion(
                prompt=force_prompt,
                max_tokens=300,
                temperature=0.7,
                stream=True
            )
            
        final_ans = ""
        for chunk in final_stream:
            text = chunk['choices'][0]['text']
            yield text
            self.last_token_count += 1
            final_ans += text
            
        self.last_generation_time = time.time() - start_time
        self.long_term_memory.add_memory(final_ans, metadata={'role': 'assistant'})
