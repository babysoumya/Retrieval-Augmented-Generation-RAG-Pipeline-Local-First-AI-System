Retrieval‑Augmented Generation (RAG) Pipeline — Local‑First AI System
This project implements a local‑first RAG pipeline that combines FAISS vector search with Ollama LLMs to deliver context‑aware answers, citations, and transparent metrics. It demonstrates backend scalability, AI/ML integration, and full‑stack observability.

🚀 Features
Async ingestion of documents with FAISS indexing

Semantic embeddings using HuggingFace MiniLM

Local LLM integration via Ollama (Mistral, Llama3, Gemma, etc.)

Custom prompts with citation instructions

Metrics tracking: latency, token counts, estimated cost

📦 Requirements
requirements.txt:

Code
aiohttp
beautifulsoup4
langchain-core
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-ollama
sentence-transformers
faiss-cpu
numpy
tiktoken
transformers
Install dependencies:

bash
pip install -r requirements.txt
⚙️ Setup
Install Ollama runtime from ollama.com/download.

Pull a model (e.g., Mistral):

bash
ollama pull mistral
Verify Ollama is running:

bash
ollama list
Prepare FAISS index in data/index using your ingestion script.

▶️ Usage
Run a single query:

bash
python query.py --question "What is BizPay?"
Run batch queries from file:

bash
python query.py --questions questions.txt
Enable concurrent processing:

bash
python query.py --questions questions.txt --concurrent
📄 Example Run
Command:

bash
python query.py --question "What is BizPay?"
Output:

json
{
  "Question": "What is BizPay?",
  "Answer": "BizPay is a conversational payments platform designed for freelancers, SMEs, and growing businesses that work with international clients. It allows users to send and receive payments instantly, process payments in real-time, and maintain predictable cash flow (source: https://www.bizpay.co/). BizPay supports 250+ payment methods, including cards and wallets, and offers a seamless onboarding process that takes only a few minutes. It also provides low fees, 24x7 support, and the ability to accept both crypto and fiat currencies with 1-click (source: https://www.bizpay.co/pricing). BizPay offers a solution for sending and collecting payments directly through WhatsApp or Telegram, making it easier for businesses to manage their money and transactions (source: https://blog.bizpay.co/post/whatsapp-payment-integration).",
  "Sources": [
    {
      "URL": "https://www.transfi.com/products/bizpay",
      "Snippet": "You simply type what you want to do, create a payment request, send money, or generate an invoice..."
    },
    {
      "URL": "https://www.transfi.com/products/bizpay",
      "Snippet": "BizPay enables real-time settlements, helping businesses maintain predictable cash flow..."
    }
  ],
  "Metrics": {
    "Total Latency": 188.56,
    "Retrieval Time": 0.19,
    "LLM Time": 103.64,
    "Post-processing Time": 84.72,
    "Documents Retrieved": 5,
    "Documents Used in Answer": 2,
    "Input Tokens": "560",
    "Output Tokens": "211",
    "Estimated Cost": "$0.0015"
  }
}
🧠 Impact
This project demonstrates:

Backend scalability with async ingestion and FAISS indexing

AI/ML integration with local LLMs and semantic embeddings

Transparency through token usage, latency, and cost metrics

Extensibility for microservices, APIs, and production workflows