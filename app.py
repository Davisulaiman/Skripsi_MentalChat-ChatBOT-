import gradio as gr
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer
)
from peft import PeftModel
from threading import Thread
import datetime
import traceback

# --- Konfigurasi Path ---
INDOBERT_PATH = "chatbot_model_multilabel_final" 
QWEN_ADAPTER_PATH = "qwen3_mental_final_v5"
QWEN_BASE_MODEL_ID = "unsloth/qwen3-4b-thinking-2507-unsloth-bnb-4bit"

models = {}

def log(msg):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")

def load_models():
    if models.get("loaded"): return
    log("--- Memuat Model... Mohon Tunggu ---")
    
    # 1. IndoBERT
    try:
        log("1. Loading IndoBERT...")
        ib_tokenizer = AutoTokenizer.from_pretrained(INDOBERT_PATH)
        ib_model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_PATH).to("cpu")
        models['indobert'] = {'tokenizer': ib_tokenizer, 'model': ib_model, 'id2label': ib_model.config.id2label}
    except Exception as e:
        log(f"Error IndoBERT: {e}")

    # 2. Qwen
    try:
        log("2. Loading Qwen 3 + Adapter...")
        qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_ADAPTER_PATH)
        qwen_tokenizer.model_max_length = 2048
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
        
        try:
            log("   - Mencoba Mode GPU...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_enable_fp32_cpu_offload=True
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                QWEN_BASE_MODEL_ID, 
                quantization_config=bnb_config, 
                device_map="auto", 
                trust_remote_code=True
            )
        except Exception:
            log("   - GPU Gagal. Beralih ke CPU Mode...")
            base_model = AutoModelForCausalLM.from_pretrained(
                QWEN_BASE_MODEL_ID, 
                device_map="cpu", 
                trust_remote_code=True
            )
        
        adapter_model = PeftModel.from_pretrained(base_model, QWEN_ADAPTER_PATH).eval()
        models['qwen'] = {'tokenizer': qwen_tokenizer, 'model': adapter_model}
    except Exception as e:
        log(f"Error Qwen: {e}")

    models["loaded"] = True
    log("--- SIAP DIGUNAKAN ---")

load_models()

# --- Helper Function untuk Ekstrak Teks ---
def extract_text(content):
    """
    Membersihkan format input Gradio. 
    Bisa berupa string biasa ATAU list dictionary [{'text': '...', 'type': 'text'}]
    """
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        # Gabungkan semua bagian text dari list
        text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('type') == 'text']
        return " ".join(text_parts)
    return str(content)

# --- Logic ---

def analyze_sentiment(history):
    if not history: return None
    
    # Ambil pesan terakhir dan bersihkan formatnya
    raw_content = history[-1]['content']
    last_user_msg = extract_text(raw_content)
    
    log(f"👤 User: {last_user_msg}")
    log("🔍 [IndoBERT] Menganalisis...")
    
    if 'indobert' not in models: return {}
    
    try:
        ib = models['indobert']
        inputs = ib['tokenizer'](last_user_msg, return_tensors="pt", truncation=True, max_length=512).to("cpu")
        with torch.no_grad():
            logits = ib['model'](**inputs).logits
        probs = torch.sigmoid(logits).squeeze()
        if probs.ndim == 0: probs = probs.unsqueeze(0)
        
        results = {ib['id2label'][i]: float(probs[i]) for i in range(len(probs)) if probs[i] > 0.15}
        log(f"✅ [IndoBERT] Selesai: {list(results.keys())}")
        return results
    except Exception as e:
        log(f"❌ [IndoBERT] Error: {e}")
        traceback.print_exc()
        return {}

def generate_thread_wrapper(model, inputs, streamer, **kwargs):
    try:
        model.generate(inputs, streamer=streamer, **kwargs)
    except Exception as e:
        log(f"❌ [Qwen Thread Error] {e}")
        traceback.print_exc()
        streamer.end()

def stream_response(history):
    history.append({"role": "assistant", "content": "⏳ Sedang berpikir..."})
    yield history

    if 'qwen' not in models:
        history[-1]['content'] = "Model error."
        yield history
        return

    qw = models['qwen']
    tokenizer = qw['tokenizer']
    model = qw['model']
    
    log("🤖 [Qwen] Memproses prompt...")
    
    # Prompt Construction
    prompt = "<|im_start|>system\nAnda adalah asisten kesehatan mental.<|im_end|>\n"
    for msg in history[:-1]:
        role = msg['role']
        # Ekstrak teks juga di sini untuk prompt
        content = extract_text(msg['content'])
        prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    
    streamer = TextIteratorStreamer(tokenizer, timeout=None, skip_prompt=True, skip_special_tokens=True)
    
    log("🚀 [Qwen] Generate dimulai...")
    
    Thread(target=generate_thread_wrapper, kwargs=dict(
        model=model,
        inputs=inputs, 
        streamer=streamer, 
        max_new_tokens=512, 
        do_sample=True, 
        top_p=0.9, 
        temperature=0.7
    )).start()
    
    generated_text = ""
    first_token = False
    
    try:
        for new_text in streamer:
            if not first_token:
                log("⚡ [Qwen] Mengetik...")
                first_token = True
            generated_text += new_text
            history[-1]['content'] = generated_text
            yield history
    except Exception as e:
        log(f"Stream Error: {e}")
        
    log("🏁 [Qwen] Selesai.")

# --- UI ---

with gr.Blocks(title="Mental Health AI") as demo:
    gr.Markdown("# 🧠 Mental Health Hybrid Bot")
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=500, label="Percakapan")
            msg = gr.Textbox(placeholder="Ketik pesan disini...", show_label=False)
            with gr.Row():
                btn_send = gr.Button("Kirim", variant="primary")
                btn_clear = gr.Button("Hapus")
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Analisis")
            label_analysis = gr.Label(num_top_classes=5)

    def add_msg(text, history):
        if history is None: history = []
        return "", history + [{"role": "user", "content": text}]

    def clear_chat(): return None, "", None

    msg.submit(add_msg, [msg, chatbot], [msg, chatbot], queue=False).then(
        analyze_sentiment, [chatbot], [label_analysis]
    ).then(
        stream_response, [chatbot], [chatbot]
    )

    btn_send.click(add_msg, [msg, chatbot], [msg, chatbot], queue=False).then(
        analyze_sentiment, [chatbot], [label_analysis]
    ).then(
        stream_response, [chatbot], [chatbot]
    )

    btn_clear.click(clear_chat, None, [chatbot, msg, label_analysis], queue=False)

if __name__ == "__main__":
    demo.queue().launch()