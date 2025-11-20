from ddgs import DDGS
from typing import List, Dict
import requests
from bs4 import BeautifulSoup
import re
import urllib3

# Suppress SSL warnings since we're disabling verification for compatibility
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def clean_text(text: str) -> str:
    """Clean extracted text from HTML."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters that might confuse the model
    text = text.strip()
    return text

def fetch_page_content(url: str, timeout: int = 5) -> str:
    """Fetch and extract main content from a web page."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        # Disable SSL verification to avoid certificate issues
        response = requests.get(url, headers=headers, timeout=timeout, verify=False)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Try to find main content area
        main_content = soup.find('main') or soup.find('article') or soup.find('body')
        
        if main_content:
            # Get text and clean it
            text = main_content.get_text()
            text = clean_text(text)
            # Limit to reasonable size (first ~4000 chars)
            return text[:4000] if len(text) > 4000 else text
        
        return ""
        
    except Exception as e:
        # Silently fail - we have fallback to description
        return ""

def search_web(query: str, max_results: int = 3) -> tuple[str, list[str]]:
    """
    Perform a web search and fetch actual content from result pages.
    Returns: (formatted_results, list_of_source_urls)
    """
    try:
        # Step 1: Get search results (URLs)
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No search results found.", []
        
        formatted_results = "Web Search Results:\n\n"
        source_urls = []
        
        # Step 2: Fetch actual content from each URL
        for i, res in enumerate(results, 1):
            url = res['href']
            title = res['title']
            source_urls.append(url)
            
            # Fetch actual page content
            content = fetch_page_content(url)
            
            if content:
                formatted_results += f"{i}. {title}\n"
                formatted_results += f"   {content[:2000]}...\n\n"
            else:
                # Fallback to description if we couldn't fetch the page
                formatted_results += f"{i}. {title}\n"
                formatted_results += f"   {res['body']}\n\n"
        
        return formatted_results, source_urls
        
    except Exception as e:
        print(f"DEBUG: Search error: {e}")
        return f"Error performing web search: {str(e)}", []
