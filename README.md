## silver-funicular

An AI agent with PDF attachments + implicit retrieval, built on LangGraph and a local Ollama model.

### Prerequisites

- Python 3.13+
- An Ollama server with a chat model (default: llama3.1:8b). Configure via env vars:
	- OLLAMA_MODEL
	- OLLAMA_BASE_URL
	- OLLAMA_TEMPERATURE

### Install

```
uv sync
# or
pip install -e .
```

### Run

```
python main.py
```

### How it finds answers

- You can attach PDF(s) with your question (CLI prompt) or just ask your question.
- If PDFs are attached, the agent ingests them first (extracts text with pypdf), caches the content to `.data/pdf_cache`,
  and uses that context to answer. This knowledge persists across the session and is cached on disk.
- If no PDFs are attached and the agent judges that a grounded answer likely needs local documents,
  it will search PDFs under a directory you configure and use their contents to answer.

### Configure search

Set these optional environment variables:

- PDF_SEARCH_DIR: directory to search for PDFs (default: current working directory)
- PDF_MAX_FILES: max PDFs to scan (default: 20)
- PDF_MAX_CHARS_PER_FILE: max characters to read from each PDF (default: 20000)
- PDF_TOP_K: how many top relevant PDFs to include (default: 2)
- PDF_CACHE_DIR: where to store cached extracted text (default: .data/pdf_cache)

Examples:

- "What are the main findings from the quarterly report?"
- "How does the architecture described in the project guide handle scaling?"
- "Summarize the safety section of the spec."

When asked for a specific year (e.g., 2018), the agent prefers documents that match that year in filename/text.