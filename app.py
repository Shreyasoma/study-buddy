import streamlit as st
from pypdf import PdfReader
from rag import chunk_text, build_index, answer_question

MAX_FILE_MB = 10
MAX_CHUNKS = 300

st.set_page_config(page_title="Study Buddy", page_icon="📚")
st.title("📚 Study Buddy")
st.caption("Upload your notes, ask a question, and get answers only from your documents.")


def extract_text(f):
    if f.name.lower().endswith(".pdf"):
        reader = PdfReader(f)
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return f.read().decode("utf-8", errors="ignore")


# 1. Upload
files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"],
                         accept_multiple_files=True)

if st.button("Process documents", disabled=not files):
    if any(f.size > MAX_FILE_MB * 1024 * 1024 for f in files):
        st.error(f"Each file must be under {MAX_FILE_MB} MB.")
    else:
        text = "\n\n".join(extract_text(f) for f in files)
        if not text.strip():
            st.error("No text found. This may be a scanned PDF (images only).")
        else:
            chunks = chunk_text(text)
            if len(chunks) > MAX_CHUNKS:
                st.error("Documents too large for this demo. Try fewer pages.")
            else:
                st.info(f"Embedding {len(chunks)} chunks. The first time can take "
                        f"a few minutes because of free-tier rate limits. "
                        f"Please don't click again while it runs.")
                bar = st.progress(0, text="Starting...")
                try:
                    st.session_state["index"] = build_index(
                        chunks,
                        progress=lambda done, total: bar.progress(
                            done / total, text=f"Embedding {done}/{total}"),
                    )
                    bar.empty()
                    st.success(f"Ready. Indexed {len(chunks)} chunks.")
                except Exception as e:
                    bar.empty()
                    st.error("Could not finish indexing. Wait a minute and click "
                             "Process documents again. Progress is saved, so it "
                             "will continue where it stopped.")
                    st.caption(f"Details: {e}")

# 2. Ask
if "index" in st.session_state:
    with st.form("ask_form"):
        question = st.text_input("Ask a question about your documents")
        asked = st.form_submit_button("Ask")

    if asked and question.strip():
        with st.spinner("Thinking..."):
            result = answer_question(question, st.session_state["index"])

        if result["found"]:
            st.write(result["answer"])
            with st.expander("Sources used"):
                for s in result["sources"]:
                    st.markdown(f"**Source {s['number']}** (match score {s['score']:.2f})")
                    st.write(s["text"])
        else:
            st.info(result["answer"])
else:
    st.write("Upload a document and click **Process documents** to begin.")