"""Hybrid structured-query and local RAG engine for the Student Performance project.

Routes numeric aggregation questions to deterministic pandas calculations and
methodology/interpretation questions to a grounded local ChromaDB + Ollama RAG pipeline.
"""
import hashlib
import json
import re
from pathlib import Path

import chromadb
import ollama
import pandas as pd
from pypdf import PdfReader

HERE = Path(__file__).parent
ROOT = HERE.parent
DATA = ROOT / "data"
NOTEBOOKS = ROOT / "notebooks"
DOCS = ROOT / "docs"

EMBED_MODEL = "nomic-embed-text:v1.5"
CHAT_MODEL = "qwen2.5:latest"
KEEP_LOADED = "30m"  # keeps the models in memory, so a pause in a demo does not slow the next answer
COLLECTION_NAME = "student_project_app"

df = pd.read_csv(DATA / "Student_performance_cleaned.csv")
# Column meanings, from the dataset's official page (UCI Machine Learning Repository).
columns = json.loads((DATA / "column_descriptions.json").read_text(encoding="utf-8"))

MAX_CHARS = 1500  # longer sections are split so each chunk stays on one topic
_collection = None


def embed(texts, kind):
    """Turn each text into a list of numbers. This model wants a label: document or query."""
    return ollama.embed(model=EMBED_MODEL, input=[f"{kind}: {t}" for t in texts], keep_alive=KEEP_LOADED)["embeddings"]


def split_long(text):
    """Split at line breaks so that each piece is about MAX_CHARS or less."""
    pieces, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > MAX_CHARS:
            pieces.append(current)
            current = ""
        current += line + "\n"
    return pieces + [current]


def notebook_chunks(path):
    """One chunk per heading: the written text plus the printed results below it."""
    sections = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "markdown":
            for line in "".join(cell["source"]).splitlines():
                if line.startswith("#") or not sections:
                    sections.append([line.strip("# "), ""])
                else:
                    sections[-1][1] += line + "\n"
        elif sections:
            # Code is skipped: people ask about results, not syntax.
            for output in cell.get("outputs", []):
                sections[-1][1] += "".join(output.get("text", []))

    return [
        {"source": f"{path.name} > {title}", "text": piece}
        for title, body in sections
        if len(body.strip()) > 40  # skip headings with nothing under them
        for piece in split_long(body)
    ]


def pdf_chunks(path):
    """One chunk per page (split at line breaks if longer than MAX_CHARS)."""
    reader = PdfReader(str(path))
    chunks = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for piece in split_long(text):
            if piece.strip():
                chunks.append({"source": f"{path.name} > page {number}", "text": piece})
    return chunks


def slide_chunks(path):
    """One chunk per slide (optional, only used when .pptx files are present in docs/)."""
    from pptx import Presentation

    chunks = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        text = "\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip())
        if text.strip():
            chunks.append({"source": f"{path.name} > slide {number}", "text": text})
    return chunks


def build_chunks():
    """Collect chunks from notebooks, PDF reports, optional slides, and column descriptions."""
    chunks = []
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        chunks += notebook_chunks(path)
    for path in sorted(DOCS.glob("*.pdf")):
        chunks += pdf_chunks(path)
    pptx_files = sorted(DOCS.glob("*.pptx"))
    if pptx_files:
        for path in pptx_files:
            chunks += slide_chunks(path)
    for name, meaning in columns.items():
        chunks.append({"source": f"Student_performance_cleaned.csv > column {name}", "text": f"The column {name} means: {meaning}."})
    return chunks


def open_database():
    """Open the saved vector database. Build it only if it is missing or the project files changed."""
    chunks = build_chunks()
    # The source is embedded with the text, because the heading often holds the topic.
    texts = [f"{c['source']}\n{c['text']}" for c in chunks]
    fingerprint = hashlib.sha256((EMBED_MODEL + "\0".join(texts)).encode()).hexdigest()
    client = chromadb.PersistentClient(path=str(HERE / "chroma_db"))
    # Its own collection, so notebooks never overwrite the one the app is using.
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        saved = client.get_collection(COLLECTION_NAME)
        if saved.metadata.get("fingerprint") == fingerprint and saved.count() == len(texts):
            return saved
        client.delete_collection(COLLECTION_NAME)
    vectors = embed(texts, "search_document")
    new = client.create_collection(
        COLLECTION_NAME, metadata={"fingerprint": fingerprint}, configuration={"hnsw": {"space": "cosine"}}
    )
    new.add(
        ids=[str(i) for i in range(len(texts))],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    return new


def get_collection():
    """Lazy-initialize and cache the ChromaDB collection."""
    global _collection
    if _collection is None:
        _collection = open_database()
    return _collection


def retrieve(question, n=8):
    hits = get_collection().query(query_embeddings=embed([question], "search_query"), n_results=n)
    return list(zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]))


RULES = """Answer the question using only the numbered passages.
- If the passages say nothing about the question, reply only: I don't know based on the project files.
- If they do, give the key facts and numbers first, then end with a one-sentence conclusion that follows from them.
- Keep it under 100 words, and put the passage number after each fact, like [2].
- Never turn a link between two things into a cause. Say "is associated with". If asked whether one thing causes, lowers or improves another, say the data cannot prove it, then describe the link."""


def answer_from_text(question):
    hits = retrieve(question)
    passages = "\n\n".join(f"[{i}] {text}" for i, (text, _, _) in enumerate(hits, start=1))
    reply = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": RULES},
            {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0, "num_ctx": 8192},  # room for all the passages
        keep_alive=KEEP_LOADED,
    )
    # The passage numbers keep the model tied to the files, but the page shows only the answer.
    answer = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", reply["message"]["content"]).strip()
    return {"kind": "text", "answer": answer}


FORM = {
    "type": "object",
    "properties": {
        "path": {"enum": ["text", "numbers"]},
        "statistic": {"enum": ["mean", "median", "min", "max", "count", "pass_rate"]},
        "column": {"enum": list(df.select_dtypes("number").columns)},
        "filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "column": {"enum": list(df.columns)},
                    "operator": {"enum": ["==", "!=", ">", ">=", "<", "<="]},
                    "value": {"type": "string", "minLength": 1},
                },
                "required": ["column", "operator", "value"],
            },
        },
        "group_by": {"enum": ["none"] + list(df.columns)},
    },
    "required": ["path", "statistic", "column", "filters", "group_by"],
}

FORM_RULES = """Turn the question into a form.
path = "numbers" only if the question asks to calculate a mean, median, min, max, count or pass rate of students.
path = "text" for everything else: meanings, reasons, methods, charts, models, predictions, clusters, limitations, links between things.
Questions that start with "does", "do", "is", "are" or "why" ask for an explanation, so they are "text".
Use G3 as the column for final grades. Use pass_rate for the share of students who pass.
Some columns hold level codes, not real amounts (studytime, traveltime, Medu, Fedu). Filter on the code, using the meanings below.
Every filter needs a value; "zero" or "no" for a number column is "0".
Add a filter only for a group named in the question. Use group_by only when the question compares groups ("by", "per", "for each").

Columns:
""" + "\n".join(f"{name}: {meaning}" for name, meaning in columns.items()) + """

Examples:
"average final grade of boys" -> {"path":"numbers","statistic":"mean","column":"G3","filters":[{"column":"sex","operator":"==","value":"M"}],"group_by":"none"}
"how many students have more than 10 absences?" -> {"path":"numbers","statistic":"count","column":"G3","filters":[{"column":"absences","operator":">","value":"10"}],"group_by":"none"}
"average absences of students who travel over an hour" -> {"path":"numbers","statistic":"mean","column":"absences","filters":[{"column":"traveltime","operator":"==","value":"4"}],"group_by":"none"}
"median age by school" -> {"path":"numbers","statistic":"median","column":"age","filters":[],"group_by":"school"}
"why is a Gantt chart wrong here?" -> {"path":"text","statistic":"mean","column":"G3","filters":[],"group_by":"none"}
"does having internet at home improve grades?" -> {"path":"text","statistic":"mean","column":"G3","filters":[],"group_by":"none"}
"is the random forest better than the decision tree?" -> {"path":"text","statistic":"mean","column":"G3","filters":[],"group_by":"none"}
"what does Walc mean?" -> {"path":"text","statistic":"mean","column":"G3","filters":[],"group_by":"none"}"""


def fill_form(question):
    reply = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": FORM_RULES}, {"role": "user", "content": question}],
        format=FORM,  # forces the reply to match the form above
        options={"temperature": 0, "num_ctx": 8192},
        keep_alive=KEEP_LOADED,
    )
    return json.loads(reply["message"]["content"])


def calculate(form):
    rows, used = df, []
    for f in form["filters"]:
        column, operator, value = f["column"], f["operator"], f["value"]
        if column == form["group_by"] and operator == "==":
            continue  # comparing groups needs all of them, not just one
        if pd.api.types.is_numeric_dtype(df[column]):
            value = float(value)
        elif value not in set(df[column]):
            raise ValueError(f"{column} has no value {value!r}. It can be: {sorted(df[column].unique())}")
        compare = {"==": "eq", "!=": "ne", ">": "gt", ">=": "ge", "<": "lt", "<=": "le"}[operator]
        rows = rows[getattr(rows[column], compare)(value)]
        used.append(f"{column} {operator} {f['value']}")
    if rows.empty:
        raise ValueError(f"No students match: {' and '.join(used)}")

    if form["statistic"] == "pass_rate":
        values, statistic, label = (rows["G3"] >= 10) * 100, "mean", "pass rate in % (G3 >= 10)"
    elif form["statistic"] == "count":
        values, statistic, label = rows["G3"], "count", "number of students"
    else:
        values, statistic, label = rows[form["column"]], form["statistic"], f"{form['statistic']} of {form['column']}"

    answer = {"kind": "numbers", "label": label, "filters": used, "students": len(rows)}
    if form["group_by"] != "none":
        groups = values.groupby(rows[form["group_by"]]).agg([statistic, "count"]).round(2)
        answer["group_by"] = form["group_by"]
        answer["table"] = [[str(name), float(value), int(count)] for name, value, count in groups.itertuples()]
    else:
        answer["value"] = f"{values.agg(statistic):.2f}".removesuffix(".00")
    return answer


def ask(question):
    form = fill_form(question)
    # One overall number never answers a "why" or yes/no question, so send those to the text path.
    if question.lower().split()[0] in {"why", "is", "are", "do", "does"} and form["group_by"] == "none":
        form["path"] = "text"
    if form["path"] == "numbers":
        try:
            return calculate(form)
        except ValueError as problem:
            return {"kind": "error", "answer": f"I could not calculate that. {problem}"}
    return answer_from_text(question)
