import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.pipeline import MultimodalRAGPipeline

st.set_page_config(page_title="Multimodal RAG", layout="wide")


@st.cache_resource(show_spinner="Loading pipeline...")
def load_pipeline() -> MultimodalRAGPipeline:
    pipeline = MultimodalRAGPipeline()
    pipeline.load_indexes()
    return pipeline


def main() -> None:
    st.title("📊 Multimodal Retrieval-Augmented Generation")
    st.caption("Query financial and academic PDFs using text or images.")

    pipeline = load_pipeline()

    with st.sidebar:
        st.header("Controls")
        prompt_strategy = st.selectbox(
            "Prompt Strategy",
            options=["cot", "few-shot", "zero-shot"],
            format_func=lambda x: x.title(),
        )
        retrieval_strategy = st.selectbox(
            "Retrieval",
            options=["hybrid", "text", "image"],
            format_func=lambda x: x.title(),
        )
        top_info = st.container()

    query = st.text_area("Enter your question", height=120)
    uploaded_image = (
        st.file_uploader("Optional image query", type=["png", "jpg", "jpeg"])
        if pipeline.config.ui.enable_image_upload
        else None
    )

    if st.button("Run Query", type="primary"):
        if not query and not uploaded_image:
            st.warning("Provide a query or upload an image.")
        else:
            try:
                with st.spinner("Retrieving context and generating response..."):
                    image_path = None
                    if uploaded_image:
                        tmp_dir = Path(tempfile.mkdtemp())
                        suffix = Path(uploaded_image.name).suffix or ".png"
                        image_path = tmp_dir / f"uploaded{suffix}"
                        image_path.write_bytes(uploaded_image.getbuffer())
                    result = pipeline.query(
                        query_text=query or "Describe the image",
                        image_path=str(image_path) if image_path else None,
                        retrieval_strategy=retrieval_strategy,
                        prompt_strategy=prompt_strategy,
                    )
                
                # Display results
                st.success("Query completed!")
                
                st.subheader("💬 Generated Answer")
                answer = result.get("answer", "No answer generated.")
                st.markdown(answer)
                
                st.divider()
                
                st.subheader("📚 Retrieved Evidence")
                if not result["contexts"]:
                    st.info("No evidence retrieved for this query.")
                else:
                    for idx, ctx in enumerate(result["contexts"], 1):
                        score = ctx.get("score", 0)
                        source = ctx.get("source", "unknown")
                        page = ctx.get("page_number", "?")
                        with st.expander(
                            f"📄 Source {idx}: {source} - page {page} (relevance: {score:.2%})"
                        ):
                            if ctx.get("image_path"):
                                st.image(ctx["image_path"], caption=ctx.get("source"), use_column_width=True)
                            content = ctx.get("content") or ctx.get("ocr_text")
                            if content:
                                st.write(content)
                            else:
                                st.info("No text content available for this evidence.")
            except Exception as e:
                st.error(f"Error processing query: {str(e)}")
                import traceback
                st.error(traceback.format_exc())

    with top_info:
        st.metric("Text chunks", pipeline.text_store.size)
        st.metric("Image chunks", pipeline.image_store.size)


if __name__ == "__main__":
    main()
