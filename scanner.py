import aiohttp
import asyncio
from bs4 import BeautifulSoup
import re
from typing import List, Optional

class DomainScanner:
    def __init__(self, timeout: int = 10):
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def fetch_page(self, session: aiohttp.ClientSession, url: str) -> Optional[str]:
        try:
            async with session.get(url, timeout=self.timeout) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    print(f"Failed to fetch {url}: Status {response.status}")
                    return None
        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return None

    def clean_text(self, html: str) -> str:
        if not html:
            return ""
        soup = BeautifulSoup(html, 'html.parser')

        # Remove script and style elements
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()

        # Get text
        text = soup.get_text()

        # Break into lines and remove leading and trailing whitespace
        lines = (line.strip() for line in text.splitlines())
        # Break multi-headlines into a line each
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        # Drop blank lines
        text = '\n'.join(chunk for chunk in chunks if chunk)

        return text

    async def scan(self, url: str) -> str:
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url

        async with aiohttp.ClientSession() as session:
            html = await self.fetch_page(session, url)
            if html:
                return self.clean_text(html)
            return ""

async def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python scanner.py <url>")
        return

    url = sys.argv[1]
    scanner = DomainScanner()
    text = await scanner.scan(url)
    print(f"--- Scanned Content from {url} ---")
    print(text[:1000] + "..." if len(text) > 1000 else text)

if __name__ == "__main__":
    asyncio.run(main())
