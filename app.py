"""
app.py — Trustworthy RAG System
Hugging Face Spaces deployment entry point.

Environment variable required (set as HF Space Secret):
  GROQ_API_KEY=<your key>

No .env file is used here; the key is read directly from os.environ.
"""

import os, time, re, json, csv, tempfile
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
import spaces

# ── Globals ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

@spaces.GPU
def dummy_gpu_function():
    pass


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY,
    temperature=0,
)

vector_db = None
experiment_log = []

# ── Helpers ────────────────────────────────────────────────────────────────────
def llm_judge(prompt: str) -> str:
    try:
        return llm.invoke(prompt).content.strip().lower()
    except Exception:
        return "no"

def compute_context_coverage(answer: str, context_text: str) -> float:
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 10]
    if not sentences:
        return 0.0
    hits = sum(
        1 for s in sentences
        if any(w in context_text.lower() for w in s.lower().split() if len(w) > 4)
    )
    return round(hits / len(sentences) * 100, 1)

def compute_specificity(answer: str) -> float:
    return min(round(len(answer.split()) / 80 * 100, 1), 100.0)

# ── PDF Upload ─────────────────────────────────────────────────────────────────
def process_upload(pdf_file):
    global vector_db
    if pdf_file is None:
        return "No file uploaded."
    try:
        loader = PyPDFLoader(pdf_file)
        new_docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50, length_function=len
        )
        new_chunks = splitter.split_documents(new_docs)
        vector_db = Chroma.from_documents(
            documents=new_chunks,
            embedding=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        return f"Indexed {len(new_chunks)} chunks from '{os.path.basename(pdf_file)}'"
    except Exception as e:
        return f"Error: {e}"

# ── Main RAG Query ─────────────────────────────────────────────────────────────
def query_rag_system(user_question, top_k, temp):
    if not user_question.strip():
        return ("Please enter a question.", "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A")
    if vector_db is None:
        return ("Upload a PDF first.", "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A")
    if not GROQ_API_KEY:
        return (
            "GROQ_API_KEY not set. Add it as a Space Secret in HF settings.",
            "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A",
        )
    try:
        t0 = time.time()
        docs_scores = vector_db.similarity_search_with_relevance_scores(
            user_question, k=int(top_k)
        )
        retrieval_time = round(time.time() - t0, 3)

        context_lines = []
        for i, (doc, score) in enumerate(docs_scores):
            page = doc.metadata.get("page", "?")
            context_lines.append(
                f"[Chunk {i+1} | Page {page} | Score: {round(score, 3)}]\n{doc.page_content}"
            )
        context_text = "\n\n".join(context_lines)
        avg_score = (
            round(sum(s for _, s in docs_scores) / len(docs_scores), 3)
            if docs_scores else 0
        )

        llm.temperature = float(temp)
        prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {user_question}\n\n"
            "Answer strictly based on the context above. Cite chunk numbers like [1]. "
            "If the answer is not in the context, respond: "
            "'Information not found in the provided document.'"
        )
        t1 = time.time()
        answer = llm.invoke(prompt).content.strip()
        generation_time = round(time.time() - t1, 3)

        # Faithfulness
        f_res = llm_judge(
            f"Context:\n{context_text}\n\nAnswer:\n{answer}\n\n"
            "Is every claim in the answer directly supported by the context? "
            "Answer exactly Yes or No."
        )
        faithfulness = 100.0 if "yes" in f_res else 0.0

        # Answer Relevancy
        r_res = llm_judge(
            f"Question: {user_question}\n\nAnswer:\n{answer}\n\n"
            "Does the answer directly and completely address the question? "
            "Answer exactly Yes or No."
        )
        relevancy = 100.0 if "yes" in r_res else 0.0

        context_coverage = compute_context_coverage(answer, context_text)
        specificity = compute_specificity(answer)

        info_not_found = (
            "not found" in answer.lower() or "not in the provided" in answer.lower()
        )
        if faithfulness == 100.0 and relevancy == 100.0:
            hal_label = "LOW RISK - Answer fully grounded in retrieved context"
        elif info_not_found:
            hal_label = "SAFE REFUSAL - Model correctly refused an out-of-scope question"
        elif faithfulness == 0.0 and relevancy == 0.0:
            hal_label = "HIGH RISK - Likely hallucination; answer not grounded"
        else:
            hal_label = "MEDIUM RISK - Partial grounding; manual review recommended"

        retrieval_quality = (
            "Excellent (>=0.7)" if avg_score >= 0.7
            else ("Good (0.5-0.7)" if avg_score >= 0.5 else "Low (<0.5)")
        )

        experiment_log.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "question": user_question,
            "top_k": int(top_k),
            "temperature": float(temp),
            "faithfulness": faithfulness,
            "relevancy": relevancy,
            "context_coverage": context_coverage,
            "specificity": specificity,
            "retrieval_time_s": retrieval_time,
            "generation_time_s": generation_time,
            "avg_retrieval_score": avg_score,
            "hallucination_label": hal_label,
            "answer": answer,
        })

        return (
            answer,
            context_text,
            hal_label,
            f"{faithfulness:.0f}%",
            f"{relevancy:.0f}%",
            f"{context_coverage:.1f}%",
            f"{specificity:.1f}%",
            f"{retrieval_time}s retrieval + {generation_time}s generation",
            f"{avg_score} ({retrieval_quality})",
        )
    except Exception as e:
        return (f"Error: {e}", "", "", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A")

# ── Experiment Table ───────────────────────────────────────────────────────────
def get_experiment_table():
    if not experiment_log:
        return "No experiments yet. Ask a question above."
    lines = [
        "Question | Top-K | Temp | Faithfulness | Relevancy | Coverage | Latency | Label",
        "-" * 110,
    ]
    for e in experiment_log:
        lat = f"{e['retrieval_time_s']}+{e['generation_time_s']}s"
        lines.append(
            f"{e['question'][:40].ljust(42)}| {str(e['top_k']).ljust(7)}"
            f"| {str(e['temperature']).ljust(6)}| {str(e['faithfulness']).ljust(14)}"
            f"| {str(e['relevancy']).ljust(11)}| {str(e['context_coverage']).ljust(10)}"
            f"| {lat.ljust(14)}| {e['hallucination_label'][:35]}"
        )
    return "\n".join(lines)

def clear_experiments():
    experiment_log.clear()
    return "Log cleared."

# ── Download Report ────────────────────────────────────────────────────────────
def generate_report():
    if not experiment_log:
        return None
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    )
    fieldnames = [
        "timestamp", "question", "top_k", "temperature", "faithfulness", "relevancy",
        "context_coverage", "specificity", "retrieval_time_s", "generation_time_s",
        "avg_retrieval_score", "hallucination_label", "answer",
    ]
    writer = csv.DictWriter(tmp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(experiment_log)
    tmp.close()
    return tmp.name

# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Monochrome(), title="Trustworthy RAG Dashboard") as demo:
    gr.Markdown("# Trustworthy RAG Evaluation Dashboard")
    gr.Markdown(
        "Upload a PDF research paper · Ask questions · See live hallucination scores · "
        "Download evaluation report  \n"
        "*GROQ_API_KEY must be set as a Space Secret in HF settings.*"
    )

    with gr.Accordion("Step 1 — Upload & Index a PDF", open=True):
        with gr.Row():
            pdf_upload = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
            upload_status = gr.Textbox(label="Index Status", interactive=False)
        upload_btn = gr.Button("Process & Index PDF", variant="secondary")
        upload_btn.click(fn=process_upload, inputs=[pdf_upload], outputs=[upload_status])
        pdf_upload.upload(fn=process_upload, inputs=[pdf_upload], outputs=[upload_status])

    with gr.Accordion("Step 2 — Ask a Question", open=True):
        with gr.Row():
            with gr.Column(scale=3):
                user_input = gr.Textbox(
                    label="Your Question",
                    placeholder="e.g. What is the main methodology?",
                    lines=2,
                )
            with gr.Column(scale=1):
                top_k_slider = gr.Slider(1, 10, value=3, step=1, label="Top-K Chunks")
                temp_slider = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature")
        submit_btn = gr.Button("Generate Answer", variant="primary")

    with gr.Accordion("Step 3 — System Output & Evaluation", open=True):
        answer_box = gr.Textbox(
            label="Generated Answer (with citations)", lines=6, interactive=False
        )
        hal_box = gr.Textbox(label="Hallucination / Safety Label", interactive=False)
        gr.Markdown("### Evaluation Metrics")
        with gr.Row():
            faith_box = gr.Textbox(label="Faithfulness (LLM-judge)", interactive=False)
            relev_box = gr.Textbox(label="Answer Relevancy (LLM-judge)", interactive=False)
            cover_box = gr.Textbox(label="Context Coverage (heuristic)", interactive=False)
            spec_box = gr.Textbox(label="Specificity (heuristic)", interactive=False)
        with gr.Row():
            latency_box = gr.Textbox(label="Latency", interactive=False)
            ret_qual_box = gr.Textbox(label="Avg Retrieval Score", interactive=False)

    with gr.Accordion("Retrieved Context Chunks", open=False):
        context_box = gr.Textbox(
            label="Chunks used to generate the answer", lines=15, interactive=False
        )

    with gr.Accordion("Experiment Comparison Log", open=False):
        gr.Markdown("Every query is auto-logged here for comparison.")
        exp_table = gr.Textbox(label="Results Table", lines=12, interactive=False)
        with gr.Row():
            refresh_btn = gr.Button("Refresh Table")
            clear_btn = gr.Button("Clear Log", variant="stop")
        clear_status = gr.Textbox(label="", interactive=False)
        refresh_btn.click(fn=get_experiment_table, inputs=[], outputs=[exp_table])
        clear_btn.click(fn=clear_experiments, inputs=[], outputs=[clear_status])

    with gr.Accordion("Download Evaluation Report", open=False):
        gr.Markdown("Generates a CSV of all logged experiments.")
        download_btn = gr.Button("Generate & Download CSV", variant="secondary")
        report_file = gr.File(label="Download Report", type="filepath")
        download_btn.click(fn=generate_report, inputs=[], outputs=[report_file])

    submit_btn.click(
        fn=query_rag_system,
        inputs=[user_input, top_k_slider, temp_slider],
        outputs=[
            answer_box, context_box, hal_box,
            faith_box, relev_box, cover_box, spec_box,
            latency_box, ret_qual_box,
        ],
    )

if __name__ == "__main__":
    demo.launch()
