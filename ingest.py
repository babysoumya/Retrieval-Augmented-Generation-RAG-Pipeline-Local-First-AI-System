"""
ingest.py — Async ingestion pipeline for RAG

Steps:
1a. Scrape product/solution pages from base URL
1b. Extract structured content
1c. Chunk → Embed → Index
"""

import asyncio
import aiohttp
import time
import os
import re
import json
import argparse
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

import tiktoken
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Constants
PRODUCTS_PATH = '/products'
SOLUTIONS_PATH = '/solutions'
RAW_HTML_DIR = 'data/raw'
STRUCTURED_JSON_PATH = 'data/cleaned/structured_data.json'
INDEX_DIR = 'data/index'
EMBED_MODEL_NAME = 'all-MiniLM-L6-v2'

# Embedding model (local, fast)
model = SentenceTransformer(EMBED_MODEL_NAME)

# Utility: create safe filename from URL
def safe_filename(url, base_url):
    path = url.replace(base_url, '').strip('/')
    path = re.sub(r'[^a-zA-Z0-9_-]', '_', path)
    return f"{path}.html"

# Utility: extract internal product/solution links
def extract_links(soup, base_url):
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        if href.startswith('/') and ('product' in href or 'solution' in href):
            links.append(urljoin(base_url, href))
    return list(set(links))

# Utility: extract structured content from HTML
def extract_content(url, html):
    soup = BeautifulSoup(html, 'html.parser')
    title = str(soup.title.string) if soup.title else ''
    desc_tag = soup.find('meta', attrs={'name': 'description'})
    short_desc = str(desc_tag['content']) if desc_tag and desc_tag.get('content') else ''
    long_desc = ' '.join([p.get_text() for p in soup.find_all('p')])
    return {
        'url': url,
        'title': title,
        'short_description': short_desc,
        'long_description': long_desc
    }

# Save raw HTML locally
def save_raw_html(url, html, base_url, folder=RAW_HTML_DIR):
    filename = safe_filename(url, base_url)
    path = os.path.join(folder, filename)
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(path):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(html)

# Save structured data to JSON
def save_to_file(data, filename=STRUCTURED_JSON_PATH):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# Async fetch single page
async def fetch_page(session, url):
    try:
        async with session.get(url) as response:
            html = await response.text()
            return url, html
    except Exception:
        return url, None

# Async crawl all product/solution pages
async def crawl_all(base_url):
    start = time.perf_counter()
    root_urls = [urljoin(base_url, PRODUCTS_PATH), urljoin(base_url, SOLUTIONS_PATH)]
    all_links = set()

    async with aiohttp.ClientSession() as session:
        # Crawl root pages
        for root in root_urls:
            _, html = await fetch_page(session, root)
            if html:
                soup = BeautifulSoup(html, 'html.parser')
                all_links.update(extract_links(soup, base_url))

        # Crawl all discovered links concurrently
        results = await asyncio.gather(*[fetch_page(session, url) for url in all_links])
        structured_data = []

        for url, html in results:
            if html:
                save_raw_html(url, html, base_url)
                structured_data.append(extract_content(url, html))

    end = time.perf_counter()
    print("\n=== Scraping Metrics ===")
    print(f"Scraping Time: {end - start:.2f}s")
    print(f"Pages Scraped: {len(results)}")
    print(f"Pages Failed: {len([r for r in results if r[1] is None])}")
    print(f"Documents Extracted: {len(structured_data)}")

    return structured_data

# Embed chunks using SentenceTransformer
def embed_chunks(chunks):
    texts = [chunk['content'] for chunk in chunks]
    vectors = model.encode(texts, show_progress_bar=True)
    return [
        {'embedding': vector.tolist(), 'metadata': chunk['metadata']}
        for vector, chunk in zip(vectors, chunks)
    ]

# Main async entry
async def main():
    overall_start = time.perf_counter()

    parser = argparse.ArgumentParser(description="Async ingestion for TransFi RAG")
    parser.add_argument('--url', type=str, required=True, help='Base URL to scrape')
    args = parser.parse_args()
    base_url = args.url.rstrip('/') + '/'

    # Step 1a: Scraping
    data = await crawl_all(base_url)
    save_to_file(data)

    # Step 1b: Chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for doc in data:
        splits = splitter.split_text(doc['long_description'])
        for i, chunk_text in enumerate(splits):
            cleaned = chunk_text.replace('\xa0', ' ').strip()
            if cleaned:
                chunks.append({
                    'content': cleaned,
                    'metadata': {
                        'source_url': doc['url'],
                        'title': doc['title'],
                        'chunk_id': i
                    }
                })

    # Token count (for metrics)
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    total_tokens = sum(len(enc.encode(chunk['content'])) for chunk in chunks)

    # Step 1c: Embedding
    embed_start = time.perf_counter()
    embeddings = embed_chunks(chunks)
    embed_time = time.perf_counter() - embed_start

    # Step 1d: Indexing
    vectors = np.array([e['embedding'] for e in embeddings]).astype('float32')
    index = faiss.IndexFlatL2(len(vectors[0]))
    index.add(vectors)

    # Wrap in LangChain vectorstore
    docs = [Document(page_content=c['content'], metadata=c['metadata']) for c in chunks]
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    vectorstore = FAISS.from_documents(docs, embedding_model)
    os.makedirs(INDEX_DIR, exist_ok=True)
    vectorstore.save_local(INDEX_DIR)

    # Final metrics
    print("\n=== Ingestion Metrics ===")
    print(f"Total Time: {time.perf_counter() - overall_start:.2f}s")
    print(f"Pages Scraped: {len(data)}")
    print(f"Total Chunks: {len(chunks)}")
    print(f"Total Tokens: {total_tokens}")
    print(f"Embedding Time: {embed_time:.2f}s")
    print(f"Index Size: {index.ntotal}")

if __name__ == '__main__':
    asyncio.run(main())
