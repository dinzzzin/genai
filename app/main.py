from fastapi import FastAPI, Response
from pydantic import BaseModel
from app.model import generate_diffusion_image, generate_ebm_image
from app.gpt_rl import generate_rl_text

app = FastAPI(
    title="Generative AI & RL Post-Trained GPT API",
    description="API for Diffusion, Energy-Based Models, and RL Post-Trained GPT",
    version="3.0.0"
)

class TextGenerationRequest(BaseModel):
    prompt: str = "who is the count of monte cristo"
    max_new_tokens: int = 20
    temperature: float = 0.7

@app.get("/")
def root():
    return {"status": "Generative AI API (Diffusion, EBM, and RL-GPT) is running"}

@app.post("/generate/diffusion")
def generate_diffusion():
    """Generate a 32x32 RGB image using the Diffusion Model."""
    image_bytes = generate_diffusion_image()
    return Response(content=image_bytes, media_type="image/png")

@app.post("/generate/ebm")
def generate_ebm():
    """Generate a 32x32 RGB image using the Energy-Based Model (Langevin Sampling)."""
    image_bytes = generate_ebm_image()
    return Response(content=image_bytes, media_type="image/png")

@app.post("/generate/text")
def generate_text(request: TextGenerationRequest):
    """Generate a formatted response using the RL post-trained GPT model."""
    output = generate_rl_text(
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature
    )
    return {
        "prompt": request.prompt,
        "response": output
    }