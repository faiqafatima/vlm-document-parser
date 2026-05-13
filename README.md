=📄 Document to Markdown Generator — QLoRA Fine-tuned Qwen2-VL

A Vision-Language AI system that converts document images into clean, structured Markdown using a fine-tuned Qwen2-VL-2B-Instruct model with QLoRA (4-bit quantization).

This project focuses on efficient multimodal learning for document understanding and structured text generation.

🚀 Features
📷 Document image → structured Markdown conversion
⚡ Lightweight fine-tuning using QLoRA (4-bit quantization)
🤖 Powered by Qwen2-VL multimodal model
🧠 Optimized for academic-style documents
🌐 Streamlit web interface
📥 Download generated Markdown output
🛠️ Tech Stack
PyTorch
Hugging Face Transformers
PEFT (QLoRA)
BitsAndBytes (4-bit quantization)
Streamlit
Pillow
📊 Model Details
Base Model: Qwen/Qwen2-VL-2B-Instruct
Fine-Tuning Method: QLoRA (Low-Rank Adaptation)
LoRA Rank: 16
Training Epochs: 5
Dataset Size: ~800 samples
Dataset: Nougat Document Dataset (academic papers)
Precision: 4-bit NF4 quantization
⚙️ Installation & Setup
git clone https://github.com/your-username/qwen2vl-document-to-markdown.git
cd qwen2vl-document-to-markdown

pip install -r requirements.txt
▶️ Run the App
streamlit run app.py
📁 Project Structure
app.py
requirements.txt
README.md
Document-to-Markdown.ipynb
Weights/
Weights Folder
adapter_config.json
adapter_model.safetensors
tokenizer.json
tokenizer_config.json
processor_config.json
chat_template.jinja
🧪 Dataset
Nougat Academic Document Dataset
Focused on structured research paper layouts
Improves performance on headings, paragraphs, and formatting
📈 Future Improvements
PDF direct support
Table extraction enhancement
OCR robustness improvements
Larger dataset fine-tuning
Multi-language document support
--How It Works
Upload a document image
Model processes visual + textual layout
Generates structured Markdown output
Download result as .md file
--Model Goal

To bridge the gap between document understanding and structured text generation using efficient multimodal fine-tuning.
