import configparser
import os

class Config:
    def __init__(self, config_file='config.ini'):
        self.config = configparser.ConfigParser()
        
        # Set defaults
        self.config['model'] = {
            'repo_id': 'bartowski/Qwen2.5-3B-Instruct-GGUF',
            'filename': 'Qwen2.5-3B-Instruct-Q4_K_M.gguf',
            'context_size': '4096',
            'temperature': '0.7',
            'max_tokens': '400'
        }
        self.config['search'] = {
            'max_results': '5',
            'timeout': '5'
        }
        self.config['memory'] = {
            'max_history': '20',
            'enable_timestamps': 'true',
            'auto_summarize': 'true',
            'summary_threshold': '15'
        }
        self.config['ui'] = {
            'enable_streaming': 'true',
            'show_token_usage': 'true',
            'refresh_rate': '20'
        }
        
        # Load from file if exists
        if os.path.exists(config_file):
            self.config.read(config_file)
    
    def get(self, section, key, fallback=None):
        return self.config.get(section, key, fallback=fallback)
    
    def getint(self, section, key, fallback=None):
        return self.config.getint(section, key, fallback=fallback)
    
    def getfloat(self, section, key, fallback=None):
        return self.config.getfloat(section, key, fallback=fallback)
    
    def getboolean(self, section, key, fallback=None):
        return self.config.getboolean(section, key, fallback=fallback)
