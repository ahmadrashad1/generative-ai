import streamlit as st
import time
import torch
from model_loader import load_sd15, load_sdxl

st.set_page_config(
    page_title="Text → Icon Generator",
    layout="centered"
)

# ----------- THEME -----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🎨 Text → Icon Generator")
st.caption("LoRA + DreamBooth | SD 1.5 & SDXL")

prompt = st.text_input("Enter icon description")

model_choice = st.selectbox(
    "Select Model",
    ["SD 1.5", "SDXL"]
)

steps = st.slider("Inference Steps", 10, 50, 30)

generate = st.button("🚀 Generate Icon")

progress_bar = st.progress(0)
status_text = st.empty()

if generate and prompt.strip():
    if model_choice == "SD 1.5":
        pipe = load_sd15()
    else:
        pipe = load_sdxl()

    start_time = time.time()

    def callback(step, timestep, latents):
        elapsed = time.time() - start_time
        avg = elapsed / (step + 1)
        remaining = avg * (steps - step - 1)

        progress_bar.progress((step + 1) / steps)
        status_text.text(
            f"Step {step + 1}/{steps} — ~{remaining:.1f}s remaining"
        )

    print("[INFO] Generation started")

    image = pipe(
        prompt,
        num_inference_steps=steps,
        callback=callback,
        callback_steps=1
    ).images[0]

    total_time = time.time() - start_time
    print(f"[INFO] Generation finished in {total_time:.2f}s")

    st.image(image, caption="Generated Icon", use_column_width=True)
    st.success(f"Done in {total_time:.2f} seconds")
