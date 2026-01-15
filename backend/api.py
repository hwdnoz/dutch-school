from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
import torch
import json
from datetime import datetime
from pathlib import Path

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
current_model_name = "google/flan-t5-base"

# Prompt template
PROMPT_PATH = Path(__file__).resolve().parent / "prompt.txt"
PROMPT_TEMPLATE = PROMPT_PATH.read_text(encoding="utf-8")

# Create logs directory
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "conversations.jsonl"

# Available models
AVAILABLE_MODELS = ["google/flan-t5-base", "yhavinga/t5-base-dutch"]

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

class ModelConfig(BaseModel):
    model: str

def log_conversation(user_input: str, model_response: str, prompt: str = None):
    """Log user input and model response to JSONL file"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "user_input": user_input,
        "model_response": model_response,
        "prompt": prompt
    }

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    # Also print to console for real-time monitoring
    print(f"\n{'='*80}")
    print(f"[{log_entry['timestamp']}]")
    print(f"USER INPUT: {user_input}")
    print(f"MODEL RESPONSE: {model_response}")
    print(f"{'='*80}\n")

def load_model(model_name):
    """Load the specified model"""
    global model, current_model_name

    print(f"Loading model: {model_name}... This may take a few minutes on first run.")

    device = 0 if torch.cuda.is_available() else -1  # Use GPU if available

    model = pipeline(
        "text2text-generation",
        model=model_name,
        device=device
    )

    current_model_name = model_name
    print(f"Model '{model_name}' loaded successfully! Using device: {'GPU' if device == 0 else 'CPU'}")

@app.on_event("startup")
async def startup():
    """Load the Hugging Face model on startup"""
    load_model(current_model_name)
    print(f"Conversation logs will be saved to: {LOG_FILE.absolute()}")

@app.get("/")
async def root():
    return {"message": "Dutch Language Learning API", "status": "running"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/logs")
async def get_logs(limit: int = 50):
    """Retrieve recent conversation logs"""
    if not LOG_FILE.exists():
        return {"logs": []}

    with open(LOG_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Get last N lines
    recent_lines = lines[-limit:]
    logs = [json.loads(line) for line in recent_lines]

    return {"logs": logs, "total": len(logs)}

@app.get("/model")
async def get_model():
    """Get current model configuration"""
    return {
        "current_model": current_model_name,
        "available_models": AVAILABLE_MODELS
    }

@app.post("/model")
async def set_model(model_config: ModelConfig):
    """Set the model to use for chat"""
    if model_config.model not in AVAILABLE_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model. Must be one of: {', '.join(AVAILABLE_MODELS)}"
        )

    # Reload the model
    try:
        load_model(model_config.model)
        return {
            "message": "Model updated successfully",
            "model": current_model_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process user input and return Dutch language correction/response
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    user_input = request.message.strip()

    if not user_input:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Craft a prompt for Dutch language learning
    prompt = PROMPT_TEMPLATE.format(user_input=user_input)

    try:
        # Generate response
        result = model(
            prompt,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            repetition_penalty=1.2
        )

        response_text = result[0]['generated_text']

        # Log the conversation
        log_conversation(user_input, response_text, prompt)

        return ChatResponse(response=response_text)

    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        print(f"ERROR: {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
