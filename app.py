import streamlit as st
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info
import gc
from pathlib import Path

st.set_page_config(page_title="Document to Markdown", layout="wide")
st.title("Document to Markdown Generator")
st.caption("Fine-tuned Qwen2-VL-2B with QLoRA on Nougat dataset")

WEIGHTS_PATH = "./Weights"
BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

INSTRUCTION = (
    "You are a document parser. Convert the document image exactly into "
    "well-structured Markdown. Preserve all headings, lists, tables, "
    "equations, and formatting. Output only the Markdown, nothing else."
)

@st.cache_resource
def load_model():
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        use_gpu = torch.cuda.is_available()

        if use_gpu:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, # Better hardware compatibility
            )
            base = Qwen2VLForConditionalGeneration.from_pretrained(
                BASE_MODEL_ID,
                quantization_config=bnb_cfg,
                device_map="auto",
                torch_dtype=torch.float16, # Better hardware compatibility
                trust_remote_code=True,
            )
        else:
            base = Qwen2VLForConditionalGeneration.from_pretrained(
                BASE_MODEL_ID,
                torch_dtype=torch.float16, # CRITICAL FIX: Cuts RAM usage in half to prevent OOM crash
                device_map="cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )

        weights_dir = Path(WEIGHTS_PATH)
        if (weights_dir / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(base, str(weights_dir))
            st.sidebar.success("Fine-tuned weights loaded")
        else:
            model = base
            st.sidebar.warning("Fine-tuned weights not found — using base model")

        processor = AutoProcessor.from_pretrained(
            BASE_MODEL_ID,
            trust_remote_code=True,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )

        model.eval()
        return model, processor

    except Exception as e:
        st.error(f"Model load failed: {e}")
        return None, None


def generate_markdown(model, processor, image, instruction, max_new_tokens=512):
    w, h = image.size
    scale = min(512 / max(w, h), 1.0)
    if scale < 1.0:
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": instruction},
        ]
    }]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=img_inputs,
        videos=vid_inputs,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    if "pixel_values" in inputs and torch.cuda.is_available():
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16) 

    with torch.no_grad():
        if torch.cuda.is_available():
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
        else:
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

    generated = out_ids[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated, skip_special_tokens=True)


st.sidebar.header("Settings")
max_tokens = st.sidebar.slider("Max output tokens", 128, 1024, 512, 64)
prompt_style = st.sidebar.selectbox(
    "Prompt style",
    ["detailed", "concise", "academic"]
)

prompts = {
    "detailed": INSTRUCTION,
    "concise":  "Convert this document image to Markdown.",
    "academic": (
        "Perform OCR on this academic document and produce clean Markdown output. "
        "Preserve section structure, mathematical notation, and references."
    ),
}

uploaded = st.file_uploader("Upload a document image", type=["png", "jpg", "jpeg"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Image")
        # FIXED YELLOW WARNING HERE
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Generated Markdown")
        with st.spinner("Loading model..."):
            model, processor = load_model()

        if model:
            with st.spinner("Generating Markdown..."):
                try:
                    result = generate_markdown(
                        model, processor, image,
                        prompts[prompt_style], max_tokens
                    )
                    st.text_area("Output", result, height=450)
                    st.download_button(
                        "Download .md file",
                        result,
                        file_name="output.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"Generation failed: {e}")
        else:
            st.error("Model failed to load.")