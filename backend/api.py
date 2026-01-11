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

# Global variable to hold the model
model = None

# Create logs directory
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "conversations.jsonl"

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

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

@app.on_event("startup")
async def load_model():
    """Load the Hugging Face model on startup"""
    global model
    print("Loading model... This may take a few minutes on first run.")

    # Use a multilingual model that supports Dutch
    # You can try different models based on performance:
    # - "google/flan-t5-base" - Good instruction following
    # - "facebook/mbart-large-50-many-to-many-mmt" - Good for multilingual
    # - "Helsinki-NLP/opus-mt-en-nl" - Translation focused

    device = 0 if torch.cuda.is_available() else -1  # Use GPU if available

    model = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=device
    )

    print(f"Model loaded successfully! Using device: {'GPU' if device == 0 else 'CPU'}")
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
    prompt = f"""You are a friendly Dutch language teacher. A student wrote in Dutch: "{user_input}"

If there are grammar or vocabulary mistakes, provide:
1. The corrected version
2. A brief explanation of the error in Dutch
3. A friendly response

If it's correct, respond naturally in Dutch and continue the conversation.

Answer in Dutch only:"""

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
