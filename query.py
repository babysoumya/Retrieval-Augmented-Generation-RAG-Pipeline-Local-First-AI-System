"""
query.py — Async RAG query engine with token metrics

Steps:
1. Load FAISS index and Ollama LLM
2. Accept single or batch questions
3. Retrieve → Generate → Token count → Output
"""

import argparse
import asyncio
import time
import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from transformers import AutoTokenizer

# Load FAISS vectorstore with MiniLM embeddings
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.load_local("data/index", embeddings, allow_dangerous_deserialization=True)

# Custom prompt template with citation instruction
prompt_template = PromptTemplate.from_template(
    """Answer the question using the provided context. Cite sources with URLs and snippets.
    Question: {question}
    Context: {context}
    Answer:"""
)

# Process a single question: retrieve → generate → measure → print
async def process_question(question, retriever, llm):
    start = time.time()

    # Step 1: Retrieve documents
    retrieval_start = time.time()
    docs = retriever.invoke(question)
    retrieval_time = time.time() - retrieval_start
    context = "\n".join([doc.page_content for doc in docs])
    used_docs = docs[:2]  # Top 2 for source display

    # Step 2: Build prompt and generate answer
    prompt = prompt_template.format(question=question, context=context)
    llm_start = time.time()
    result = llm.invoke(prompt)
    llm_time = time.time() - llm_start

    # Step 3: Token counting (simulated using BERT tokenizer)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    answer_text = result if isinstance(result, str) else str(result)
    input_token_count = len(tokenizer.encode(context + question))
    output_token_count = len(tokenizer.encode(answer_text))
    estimated_cost = round((input_token_count + output_token_count) / 1000 * 0.002, 4)

    # Step 4: Post-processing time
    post_time = time.time() - (start + retrieval_time + llm_time)

    # Step 5: Output result and metrics
    output = {
        "Question": question,
        "Answer": result,
        "Sources": [
            {
                "URL": doc.metadata.get("source_url", "N/A"),
                "Snippet": doc.page_content[:100]
            } for doc in used_docs
        ],
        "Metrics": {
            "Total Latency": round(time.time() - start, 2),
            "Retrieval Time": round(retrieval_time, 2),
            "LLM Time": round(llm_time, 2),
            "Post-processing Time": round(post_time, 2),
            "Documents Retrieved": len(docs),
            "Documents Used in Answer": len(used_docs),
            "Input Tokens": f"{input_token_count:,}",
            "Output Tokens": f"{output_token_count:,}",
            "Estimated Cost": f"${estimated_cost:.4f}"
        }
    }

    print(json.dumps(output, indent=2))
    return output

# Load questions from file
def load_questions_from_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# Main entry point
async def main():
    parser = argparse.ArgumentParser(description="Query TransFi RAG index")
    parser.add_argument("--question", type=str, help="Single question")
    parser.add_argument("--questions", type=str, help="Path to file with questions")
    parser.add_argument("--concurrent", action="store_true", help="Enable concurrent processing")
    args = parser.parse_args()

    # Load vectorstore and LLM
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = OllamaLLM(model="mistral")

    # Handle single or batch mode
    if args.question:
        await process_question(args.question, retriever, llm)
    elif args.questions:
        questions = load_questions_from_file(args.questions)
        if args.concurrent:
            await asyncio.gather(*[
                process_question(q, retriever, llm) for q in questions
            ])
        else:
            for q in questions:
                await process_question(q, retriever, llm)
    else:
        print("Please provide --question or --questions")

if __name__ == "__main__":
    asyncio.run(main())
