import asyncio
import sys
import argparse
from scanner import DomainScanner
from analyzer import AIAnalyzer
import time

async def run_hst_scan(url: str, max_tokens: int):
    print(f"[*] Starting HST Live Scan for: {url}")

    # 1. Fetch live data
    start_time = time.time()
    scanner = DomainScanner()
    print("[*] Fetching and cleaning live data...")
    scanned_text = await scanner.scan(url)

    if not scanned_text:
        print("[!] No content could be fetched from the domain.")
        return

    fetch_time = time.time() - start_time
    print(f"[+] Fetched {len(scanned_text)} characters in {fetch_time:.2f}s")

    # 2. Analyze data
    print("[*] Initializing HSTv8 AI Analyzer...")
    analyzer_start = time.time()
    analyzer = AIAnalyzer()

    print("[*] Analyzing live data (no training required)...")
    analysis = analyzer.analyze_text(scanned_text, max_new_tokens=max_tokens)

    analysis_time = time.time() - analyzer_start
    print(f"[+] Analysis completed in {analysis_time:.2f}s")

    print("\n" + "="*30 + " LIVE ANALYSIS " + "="*30)
    print(analysis)
    print("="*75)

    total_time = time.time() - start_time
    print(f"[*] Total execution time: {total_time:.2f}s")

def main():
    parser = argparse.ArgumentParser(description="HST Live Domain Scanner & AI Analyzer")
    parser.add_argument("domain", help="The domain or URL to scan (e.g., example.com)")
    parser.add_argument("--max-tokens", type=int, default=150, help="Maximum tokens for AI analysis")

    args = parser.parse_args()

    try:
        asyncio.run(run_hst_scan(args.domain, args.max_tokens))
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
    except Exception as e:
        print(f"\n[!] An error occurred: {e}")

if __name__ == "__main__":
    main()
