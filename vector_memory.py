import sqlite3
import json
import numpy as np
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from typing import List, Dict, Any
import os
from config_loader import Config
from suppress_output import suppress_stdout_stderr

class VectorMemory:
    def __init__(self, config_file='config.ini'):
        self.config = Config(config_file)
        self.db_path = 'vector_memory.db'
        self.model = None 
        self._init_db()
        self._load_model() # Preload model

    def _load_model(self):
        if self.model is None:
            repo_id = self.config.get('embedding', 'repo_id')
            filename = self.config.get('embedding', 'filename')
            n_ctx = self.config.getint('embedding', 'context_size')
            
            print(f"Loading embedding model {repo_id}...")
            try:
                model_path = hf_hub_download(repo_id=repo_id, filename=filename)
                with suppress_stdout_stderr():
                    self.model = Llama(
                        model_path=model_path, 
                        n_ctx=n_ctx,
                        embedding=True,
                        verbose=False
                    )
                print("Embedding model loaded.")
            except Exception as e:
                print(f"Error loading embedding model: {e}")
                raise

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS memories
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      content TEXT,
                      embedding BLOB,
                      metadata TEXT)''')
        conn.commit()
        conn.close()

    def add_memory(self, content: str, metadata: Dict[str, Any] = None):
        """Add a text memory to the database."""
        self._load_model()
        
        # Generate embedding
        # Llama.create_embedding returns a list of floats
        with suppress_stdout_stderr():
            embedding_list = self.model.create_embedding(content)['data'][0]['embedding']
        embedding = np.array(embedding_list, dtype=np.float32)
        embedding_bytes = embedding.tobytes()
        
        meta_json = json.dumps(metadata or {})
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("INSERT INTO memories (content, embedding, metadata) VALUES (?, ?, ?)",
                  (content, embedding_bytes, meta_json))
        conn.commit()
        conn.close()

    def search(self, query: str, limit: int = 3, threshold: float = 0.3) -> List[Dict[str, Any]]:
        """Search for relevant memories."""
        self._load_model()
        
        with suppress_stdout_stderr():
            embedding_list = self.model.create_embedding(query)['data'][0]['embedding']
        query_embedding = np.array(embedding_list, dtype=np.float32)
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT id, content, embedding, metadata FROM memories")
        rows = c.fetchall()
        conn.close()
        
        if not rows:
            return []
            
        results = []
        for row in rows:
            id, content, emb_bytes, meta_json = row
            # Convert bytes back to numpy array
            embedding = np.frombuffer(emb_bytes, dtype=np.float32)
            
            # Calculate cosine similarity
            norm_q = np.linalg.norm(query_embedding)
            norm_e = np.linalg.norm(embedding)
            
            if norm_q == 0 or norm_e == 0:
                similarity = 0
            else:
                similarity = np.dot(query_embedding, embedding) / (norm_q * norm_e)
            
            if similarity >= threshold:
                results.append({
                    'id': id,
                    'content': content,
                    'metadata': json.loads(meta_json),
                    'score': float(similarity)
                })
        
        # Sort by similarity desc
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:limit]

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve the last N messages/memories."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT content, metadata FROM memories ORDER BY id DESC LIMIT ?", (limit,))
        rows = c.fetchall()
        conn.close()
        
        results = []
        for row in reversed(rows): # Return in chronological order
            content, meta_json = row
            metadata = json.loads(meta_json)
            results.append({
                'content': content,
                'role': metadata.get('role', 'unknown'),
                'metadata': metadata
            })
        return results

    def undo_last_exchange(self) -> bool:
        """Remove the last user message and assistant response."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT id, metadata FROM memories ORDER BY id DESC LIMIT 2")
        rows = c.fetchall()
        
        if len(rows) == 2:
            # Check roles if possible, or just assume last 2
            # meta1 = json.loads(rows[0][1]) # Last message (Assistant)
            # meta2 = json.loads(rows[1][1]) # Second to last (User)
            
            c.execute("DELETE FROM memories WHERE id IN (?, ?)", (rows[0][0], rows[1][0]))
            conn.commit()
            conn.close()
            return True
        conn.close()
        return False

    def get_memory_count(self) -> int:
        """Return total number of memories."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM memories')
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def export_memory(self, filepath: str):
        """Export all memories to JSON."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT content, metadata FROM memories ORDER BY id")
        rows = c.fetchall()
        conn.close()
        
        data = []
        for content, meta_json in rows:
            data.append({
                'content': content,
                'metadata': json.loads(meta_json)
            })
            
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def import_memory(self, filepath: str):
        """Import memories from JSON."""
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        self.clear()
        for item in data:
            self.add_memory(item['content'], metadata=item.get('metadata'))

    def clear(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("DELETE FROM memories")
        conn.commit()
        conn.close()
