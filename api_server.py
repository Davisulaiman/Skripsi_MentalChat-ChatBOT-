import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel
import json
import os

# --- Configuration ---
# Paths to your local models
QWEN_ADAPTER_PATH = "./qwen3_mental_final_v5"
INDOBERT_PATH = "./chatbot_model_multilabel_final"

# Base model ID for Qwen (taken from your adapter_config.json)
# If you have this downloaded manually elsewhere, change this string to that path.
QWEN_BASE_MODEL_ID = "unsloth/qwen3-4b-thinking-2507-unsloth-bnb-4bit"

# Setup FastAPI
app = FastAPI(title="Hybrid Qwen-IndoBERT Chatbot API")

# Global variables to hold models
models = {}

class ChatRequest(BaseModel):
    text: str

def load_indobert():
    """Loads the IndoBERT classification model and tokenizer."""
    print(f"Loading IndoBERT from {INDOBERT_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(INDOBERT_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_PATH)
        
        # Move to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval() # Set to inference mode
        
        return tokenizer, model, device
    except Exception as e:
        print(f"Error loading IndoBERT: {e}")
        raise e

def load_qwen_hybrid():
    """Loads the Qwen Base model + Local Adapter."""
    print(f"Loading Qwen Base ({QWEN_BASE_MODEL_ID}) with Adapter ({QWEN_ADAPTER_PATH})...")
    try:
        # Quanitization config for 4-bit loading (efficient memory usage)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        # 1. Load Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(QWEN_ADAPTER_PATH)
        
        # 2. Load Base Model
        base_model = AutoModelForCausalLM.from_pretrained(
            QWEN_BASE_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto", # Automatically handles GPU distribution
            trust_remote_code=True
        )

        # 3. Load Adapter (PEFT)
        # We attach the local adapter weights to the base model
        model = PeftModel.from_pretrained(base_model, QWEN_ADAPTER_PATH)
        model.eval()
        
        return tokenizer, model
    except Exception as e:
        print(f"Error loading Qwen: {e}")
        raise e

@app.on_event("startup")
async def startup_event():
    """Initialize models on server startup."""
    # Load IndoBERT
    ib_tokenizer, ib_model, ib_device = load_indobert()
    models['indobert'] = {
        'tokenizer': ib_tokenizer,
        'model': ib_model,
        'device': ib_device
    }
    
    # Load Qwen
    qwen_tokenizer, qwen_model = load_qwen_hybrid()
    models['qwen'] = {
        'tokenizer': qwen_tokenizer,
        'model': qwen_model
    }
    print("All models loaded successfully!")

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if not models:
        raise HTTPException(status_code=500, detail="Models not loaded")
        
    input_text = request.text
    response_data = {
        "input_text": input_text,
        "response_qwen": None,
        "classification_indobert": None
    }

    # --- 1. IndoBERT Processing (Classification) ---
    try:
        ib = models['indobert']
        inputs = ib['tokenizer'](
            input_text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=512
        ).to(ib['device'])

        with torch.no_grad():
            outputs = ib['model'](**inputs)
        
        # Apply Sigmoid since it's multi-label
        probs = torch.sigmoid(outputs.logits).cpu().squeeze()
        
        # Get labels > 0.5 threshold
        id2label = ib['model'].config.id2label
        active_labels = []
        
        # Handle case where batch size might be 1 (squeeze results in 1D tensor)
        if probs.ndim == 0:
            probs = probs.unsqueeze(0)
            
        for idx, prob in enumerate(probs):
            if prob > 0.5: # Threshold
                active_labels.append(id2label[idx])
        
        # Fallback if no confidence > 0.5, maybe take top 1? 
        # For now, we return empty list or detected labels
        if not active_labels:
            # Optional: Return the highest probability label if none crossed threshold
            top_idx = torch.argmax(probs).item()
            if probs[top_idx] > 0.3: # Lower threshold fallback
                active_labels.append(id2label[top_idx])
            else:
                active_labels.append("tidak diketahui")

        response_data['classification_indobert'] = active_labels

    except Exception as e:
        response_data['classification_indobert'] = f"Error: {str(e)}"

    # --- 2. Qwen Processing (Generation) ---
    try:
        qw = models['qwen']
        tokenizer = qw['tokenizer']
        model = qw['model']

        # Format prompt (ChatML or raw)
        # Using apply_chat_template if available, otherwise raw concatenation
        messages = [
            {"role": "system", "content": "You are a helpful mental health assistant."},
            {"role": "user", "content": input_text}
        ]
        
        try:
            text_input = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except Exception:
            # Fallback if template fails
            text_input = f"User: {input_text}\nAssistant:"

        model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

        # Decode output, removing input prompt
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        response_data['response_qwen'] = response_text

    except Exception as e:
        response_data['response_qwen'] = f"Error: {str(e)}"

    return response_data

if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
