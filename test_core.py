import unittest
import os
from memory import init_db, add_message, get_conversation, clear_history, DB_PATH
from web_search import search_web

class TestChatAssistant(unittest.TestCase):
    def setUp(self):
        # Use a test database
        self.original_db_path = DB_PATH
        # We can't easily change the global DB_PATH in the imported module without reloading, 
        # so we'll just test on the main DB for now but clear it before/after.
        # In a real app, we'd refactor memory.py to accept a db path.
        init_db()
        clear_history()

    def tearDown(self):
        clear_history()

    def test_memory_persistence(self):
        add_message("user", "Hello")
        add_message("assistant", "Hi there")
        
        history = get_conversation()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]['role'], "user")
        self.assertEqual(history[0]['content'], "Hello")
        self.assertEqual(history[1]['role'], "assistant")
        self.assertEqual(history[1]['content'], "Hi there")

    def test_web_search(self):
        # This tests if the search function runs without error and returns a string.
        # We don't assert specific content as search results change.
        result = search_web("python programming language")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)
        self.assertIn("Python", result)

if __name__ == '__main__':
    unittest.main()
