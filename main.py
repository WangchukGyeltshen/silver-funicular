import os
from dotenv import load_dotenv
from typing import Annotated, Literal, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

# Use a local Ollama model
# Allow configuration via environment variables with sensible defaults
model_name = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
try:
  temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
except ValueError:
  temperature = 0.7

llm = ChatOllama(
  model=model_name,
  base_url=base_url,
  temperature=temperature,
)

class Plan(BaseModel):
  use_pdf: bool = Field(..., description="True if the agent should consult local PDFs to answer.")
  keywords: list[str] = Field(default_factory=list, description="Key terms to search for in filenames and text.")
  years: list[str] = Field(default_factory=list, description="4-digit years mentioned in the question.")
  entities: list[str] = Field(default_factory=list, description="Organizations or proper nouns in the question.")

class State(TypedDict):
  messages: Annotated[list, add_messages]
  use_pdf: Optional[bool]
  keywords: Optional[list[str]]
  years: Optional[list[str]]
  entities: Optional[list[str]]
  pdf_context: Optional[str]
  attachments: Optional[list[str]]
  knowledge: Optional[dict]

def plan(state: State):
  last_message = state["messages"][-1]
  planner = llm.with_structured_output(Plan)

  result = planner.invoke([
    {
      "role": "system",
      "content": (
        "Decide whether answering the user's question likely requires consulting local PDFs.\n"
        "Return use_pdf=true if: the question appears to be about content that may exist in local documents,\n"
        "references reports/papers/guides, or if a grounded answer would benefit from documents.\n"
        "Also extract: (a) 3-6 concise keywords, (b) any 4-digit years (e.g., 2018), and (c) organizations/proper nouns."
      ),
    },
    {"role": "user", "content": last_message.content},
  ])

  # Heuristic safety net to better trigger retrieval for factual/org/year questions
  def _heuristic_plan(q: str) -> tuple[bool, list[str], list[str], list[str]]:
    import re
    q_l = q.lower()
    finance_terms = [
      "income", "revenue", "profit", "turnover", "earnings", "annual", "financial", "statement", "report",
    ]
    years = re.findall(r"\b(?:19|20)\d{2}\b", q)
    has_year = bool(years)
    has_fin = any(t in q_l for t in finance_terms)
    # Grab capitalized tokens as potential org/proper nouns
    caps = [tok.strip(".,:?;!()[]{}\"'") for tok in q.split() if tok.istitle() and len(tok) > 2]
    kws: list[str] = list(set(caps))
    if has_year:
      # Add the concrete full years (e.g., 2018)
      kws.extend(years)
    # Trigger if year+finance or mentions report/financial doc or enough proper nouns
    trigger = (has_year and has_fin) or ("report" in q_l or "financial" in q_l) or len(caps) >= 2
    return trigger, list(dict.fromkeys(kws)), years, caps

  h_use, h_kws, h_years, h_entities = _heuristic_plan(last_message.content)
  use_pdf = bool(result.use_pdf or h_use)
  # Merge and de-duplicate keywords
  merged_kws: list[str] = []
  seen = set()
  for kw in (result.keywords or []) + h_kws:
    k = kw.strip()
    if not k:
      continue
    if k.lower() in seen:
      continue
    seen.add(k.lower())
    merged_kws.append(k)
  # Merge years and entities
  def _merge_str_lists(a: Optional[list[str]], b: Optional[list[str]]) -> list[str]:
    out: list[str] = []
    seen2 = set()
    for x in (a or []) + (b or []):
      s = x.strip()
      if not s:
        continue
      if s.lower() in seen2:
        continue
      seen2.add(s.lower())
      out.append(s)
    return out

  merged_years = _merge_str_lists(result.years if hasattr(result, 'years') else [], h_years)
  merged_entities = _merge_str_lists(result.entities if hasattr(result, 'entities') else [], h_entities)

  return {"use_pdf": use_pdf, "keywords": merged_kws, "years": merged_years, "entities": merged_entities}

def router(state: State):
  # If user attached PDFs this turn, prioritize ingesting them
  attachments = state.get("attachments") or []
  if attachments:
    return {"next": "attachments_ingest"}
  if state.get("use_pdf"):
    return {"next": "pdf_retrieve"}
  return {"next": "agent"}

def _score(text: str, filename: str, keywords: list[str], years: Optional[list[str]] = None) -> int:
  import re
  t = text.lower()
  f = filename.lower()
  score = 0
  for kw in keywords:
    k = kw.lower()
    score += t.count(k)
    if k in f:
      score += 3
  # Strong year preference if provided
  years_set = set((years or []))
  for y in years_set:
    y_l = y.lower()
    if y_l in f:
      score += 25  # strong filename-year boost
    y_hits = t.count(y_l)
    if y_hits:
      score += min(10, y_hits)
  return score


def pdf_retrieve(state: State):
  """Search local PDFs for relevant text based on keywords and attach it as system context."""
  from pathlib import Path
  try:
    from pypdf import PdfReader  # type: ignore
  except Exception:
    return {"messages": [{
      "role": "assistant",
      "content": "PDF retrieval requires the 'pypdf' package. Please install it and try again.",
    }]}

  keywords = state.get("keywords") or []
  years = state.get("years") or []
  search_root = os.getenv("PDF_SEARCH_DIR", os.getcwd())
  max_files = int(os.getenv("PDF_MAX_FILES", "20"))
  max_chars_per_file = int(os.getenv("PDF_MAX_CHARS_PER_FILE", "20000"))
  top_k = int(os.getenv("PDF_TOP_K", "2"))

  root = Path(search_root)
  if not root.exists():
    return {"messages": [{
      "role": "assistant",
      "content": f"Search directory does not exist: {root}",
    }]}

  pdf_paths: list[Path] = []
  for p in root.rglob("*.pdf"):
    pdf_paths.append(p)
    if len(pdf_paths) >= max_files:
      break

  scored: list[tuple[int, Path, str]] = []
  for p in pdf_paths:
    try:
      reader = PdfReader(str(p))
      texts: list[str] = []
      chars = 0
      for page in reader.pages:
        t = page.extract_text() or ""
        if not t:
          continue
        texts.append(t)
        chars += len(t)
        if chars >= max_chars_per_file:
          break
      doc_text = "\n\n".join(texts)
      score = _score(doc_text, p.name, keywords, years)
      # If years are provided and this doc has zero year matches in filename and text, penalize hard
      if years:
        has_year_fn = any(y.lower() in p.name.lower() for y in years)
        has_year_text = any(y.lower() in doc_text.lower() for y in years)
        if not (has_year_fn or has_year_text):
          score -= 30
      scored.append((score, p, doc_text))
    except Exception:
      continue

  scored.sort(key=lambda x: x[0], reverse=True)
  top = [s for s in scored if s[0] > 0][:top_k] if keywords else scored[:top_k]

  if not top:
    tips = (
      "I couldn't find relevant content in local PDFs. "
      "Tip: set PDF_SEARCH_DIR to your documents folder and ensure filenames include distinctive terms "
      "(e.g., organization and year)."
    )
    return {"messages": [{"role": "assistant", "content": tips}]}

  blocks: list[str] = []
  for score, path, text in top:
    snippet = text[:15000]
    if len(text) > 15000:
      snippet += "\n\n[...truncated...]"
    blocks.append(f"[SOURCE: {path}]\n{snippet}")

  context = "\n\n".join(blocks)
  # Attach as a system message so the agent uses it
  # Also write to state knowledge so it's kept for this session
  state_knowledge = state.get("knowledge") or {}
  state_knowledge["retrieval_context"] = context
  return {"messages": [{"role": "system", "content": f"[PDF CONTEXT]\n{context}"}], "knowledge": state_knowledge}


def attachments_ingest(state: State):
  """Ingest attached PDFs, extract text, cache to disk, and attach as system context."""
  from pathlib import Path
  import hashlib
  import json
  try:
    from pypdf import PdfReader  # type: ignore
  except Exception:
    return {"messages": [{
      "role": "assistant",
      "content": "PDF ingestion requires the 'pypdf' package. Please install it and try again.",
    }]}

  def _cache_dir() -> Path:
    d = Path(os.getenv("PDF_CACHE_DIR", ".data/pdf_cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d

  def _file_sig(p: Path) -> str:
    try:
      stat = p.stat()
      return f"{p.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    except Exception:
      return f"{p.resolve()}|0|0"

  def _cache_path(sig: str) -> Path:
    h = hashlib.sha256(sig.encode("utf-8")).hexdigest()
    return _cache_dir() / f"{h}.json"

  attachments = state.get("attachments") or []
  if not attachments:
    return {"messages": [{"role": "assistant", "content": "No attachments provided."}]}

  blocks: list[str] = []
  knowledge = state.get("knowledge") or {}
  for a in attachments:
    p = Path(a).expanduser()
    if not p.is_absolute():
      p = Path.cwd() / p
    if not (p.exists() and p.suffix.lower() == ".pdf"):
      blocks.append(f"[SOURCE: {p}]\n<Not found or not a PDF>")
      continue

    sig = _file_sig(p)
    cpath = _cache_path(sig)
    text: Optional[str] = None
    if cpath.exists():
      try:
        data = json.loads(cpath.read_text(encoding="utf-8"))
        text = data.get("text")
      except Exception:
        text = None
    if text is None:
      try:
        reader = PdfReader(str(p))
        parts: list[str] = []
        for page in reader.pages:
          parts.append(page.extract_text() or "")
        text = "\n\n".join(parts)
        # Write cache
        try:
          cpath.write_text(json.dumps({"sig": sig, "source": str(p), "text": text}, ensure_ascii=False), encoding="utf-8")
        except Exception:
          pass
      except Exception as e:
        blocks.append(f"[SOURCE: {p}]\n<Failed to read PDF: {e}>")
        continue

    # Limit very large context
    snippet = (text or "")[:20000]
    if text and len(text) > 20000:
      snippet += "\n\n[...truncated...]"
    blocks.append(f"[SOURCE: {p}]\n{snippet}")
    # Store in session knowledge
    knowledge[str(p)] = text or ""

  if not blocks:
    return {"messages": [{"role": "assistant", "content": "No valid PDFs were ingested."}]}

  context = "\n\n".join(blocks)
  return {"messages": [{"role": "system", "content": f"[PDF CONTEXT]\n{context}"}], "knowledge": knowledge}


def agent(state: State):
  last_message = state["messages"][-1]
  messages = [
    {
      "role": "system",
      "content": (
        "You are a precise QA assistant over provided PDF context.\n"
        "- If the question mentions a specific year, answer ONLY for that year.\n"
        "- Prefer numeric values as requested (e.g., income/revenue) with brief units.\n"
        "- Keep the answer concise (1-2 lines).\n"
        "- Include a short source citation: filename and page if obvious.\n"
        "- If the requested value is not found in the provided context, say you couldn't find it in the scanned documents."
      ),
    },
    {"role": "user", "content": last_message.content},
  ]
  reply = llm.invoke(messages)
  return {"messages": [{"role": "assistant", "content": reply.content}]}


graph_builder = StateGraph(State)

graph_builder.add_node("plan", plan)
graph_builder.add_node("router", router)
graph_builder.add_node("attachments_ingest", attachments_ingest)
graph_builder.add_node("pdf_retrieve", pdf_retrieve)
graph_builder.add_node("agent", agent)

graph_builder.add_edge(START, "plan")
graph_builder.add_edge("plan", "router")

graph_builder.add_conditional_edges(
  "router",
  lambda state: state.get("next"),
  {"attachments_ingest": "attachments_ingest", "pdf_retrieve": "pdf_retrieve", "agent": "agent"}
)

graph_builder.add_edge("attachments_ingest", "agent")
graph_builder.add_edge("pdf_retrieve", "agent")
graph_builder.add_edge("agent", END)


graph = graph_builder.compile()

def run_chatbot():
  state: State = {"messages": [], "use_pdf": None, "keywords": None, "pdf_context": None, "attachments": [], "knowledge": {}}

  while True:
    user_input = input("Message: ")
    if user_input == "exit":
      print("Bye")
      break

    # Optional: ask for PDF attachments each turn (comma-separated paths)
    attach_input = input("Attach PDF path(s) (comma-separated, or blank): ").strip()
    attachments = [p.strip() for p in attach_input.split(",") if p.strip()] if attach_input else []

    state["attachments"] = attachments

    state["messages"] = state.get("messages", []) + [
      {"role": "user", "content": user_input}
    ]

    state = graph.invoke(state)

    if state.get("messages") and len(state["messages"]) > 0:
      last_message = state["messages"][-1]
      print(f"Assistant: {last_message.content}")


if __name__ == "__main__":
    run_chatbot()