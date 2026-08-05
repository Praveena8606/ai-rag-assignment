import streamlit as st

from rag_service import (
    answer_question,
    collection_is_ready,
    index_documents,
)

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
)

st.title("📄 PDF RAG Assistant")

if "indexed" not in st.session_state:
    st.session_state.indexed = collection_is_ready()

if st.session_state.indexed:
    st.success("PDF documents are already indexed and ready.")

if st.button("Re-index PDF Documents"):
    with st.spinner("Indexing all PDF documents..."):
        total = index_documents()

    st.session_state.indexed = True
    st.success(f"Successfully indexed {total} chunks.")

question = st.text_input("Ask a question about the PDFs")

if st.button("Get Answer"):
    if not st.session_state.indexed:
        st.warning("Please index the documents first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Generating answer..."):
                result = answer_question(question)

            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Sources")

            for source in result["sources"]:
                st.markdown(
                    f"**Document:** {source['document_name']}"
                )
                st.markdown(
                    f"**Page:** {source['page_number']}"
                )
                st.markdown("**Retrieved Text:**")
                st.code(source["text"])
                st.divider()

        except Exception as error:
            st.error(f"Unable to generate answer: {error}")