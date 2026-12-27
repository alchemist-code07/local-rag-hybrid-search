from pathlib import Path
import streamlit as st

from rag import DATA_DIR, answer, build_index, format_source, retrieve

st.title("Ask my documents")


@st.cache_resource
def get_index():
    """Open or build the ChromaDB index once and reuse it across reruns."""
    return build_index()


def save_uploads(uploads, data_dir: Path = DATA_DIR, overwrite: bool = False) -> tuple[list[str], list[str]]:
    """Save uploaded files into data_dir safely and report (saved, skipped) names."""
    data_dir.mkdir(parents=True, exist_ok=True)
    saved, skipped = [], []
    for uploaded in uploads:
        name = Path(uploaded.name).name  # strip any directory parts from client filename
        dest = data_dir / name
        if dest.exists() and not overwrite:
            skipped.append(name)
            continue
        dest.write_bytes(uploaded.getbuffer())
        saved.append(name)
    return saved, skipped


with st.sidebar:
    st.header("Documents")
    with st.form("upload_form", clear_on_submit=True):
        uploads = st.file_uploader(
            "Upload .txt, .md, or .pdf",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        overwrite = st.checkbox("Overwrite existing files", value=False)
        submitted = st.form_submit_button("Add to knowledge base")

    if submitted:
        if not uploads:
            st.warning("Pick at least one file first.")
        else:
            saved, skipped = save_uploads(uploads, overwrite=overwrite)
            if saved:
                with st.spinner("Indexing uploaded files..."):
                    get_index.clear()
                    get_index()
                st.success(f"Added: {', '.join(saved)}")
            if skipped:
                st.warning(f"Already exists (skipped): {', '.join(skipped)}")

index = get_index()
st.sidebar.caption(f"Indexed chunks: {index.count() if index else 0}")

if index is None:
    st.info("Upload a .txt, .md, or .pdf file in the sidebar to get started.")
    st.stop()

question = st.chat_input("Ask a question")
if question:
    st.chat_message("user").write(question)
    with st.spinner("Searching and thinking..."):
        chunks = retrieve(question, index)
        reply = answer(question, chunks)
    st.chat_message("assistant").write(reply)
    with st.expander("Sources"):
        for n, c in enumerate(chunks, 1):
            label = format_source(c["source"], page=c["page"], heading=c["heading"])
            st.markdown(f"**[{n}] {label}**")
            st.text(c["text"])
