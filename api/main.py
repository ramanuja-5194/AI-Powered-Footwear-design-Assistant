from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
from PIL import Image
import io
import os
import sys

# add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.stylegan.text_to_design import StyleGANTextToDesignModel
from utils.helpers import tensor_to_image, load_checkpoint

app = FastAPI(title="AI Fashion Design Assistant API")

device = "cuda" if torch.cuda.is_available() else "cpu"
text_to_design_model = None


class TextPrompt(BaseModel):
    text: str
    num_samples: int = 1


@app.on_event("startup")
async def load_model():
    global text_to_design_model

    print(f"Loading StyleGAN Text-to-Design model on device: {device}")

    # Model must match training architecture EXACTLY
    model = StyleGANTextToDesignModel(
        text_embedding_dim=512,
        z_dim=512,
        w_dim=512,
        image_channels=3
    ).to(device)

    ckpt = "./checkpoints/text_to_design_final.pth"

    if os.path.exists(ckpt):
        try:
            load_checkpoint(model, None, ckpt, device=device)
            print(f"Loaded checkpoint: {ckpt}")
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
    else:
        print(f"WARNING: Checkpoint not found at {ckpt}. Model will use random weights.")

    text_to_design_model = model

@app.get("/")
async def root():
    return {
        "message": "Fashion Design Assistant API (Text-to-Design)",
        "endpoint": "/generate (POST)",
        "device": device
    }


@app.post("/generate")
async def generate_design(prompt: TextPrompt):
    if text_to_design_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        with torch.no_grad():
            images = text_to_design_model.generate(
                text=prompt.text,
                device=device,
                num_samples=prompt.num_samples
            )

        # Convert first sample to PNG
        img = tensor_to_image(images[0])
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)

        return StreamingResponse(buffer, media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": text_to_design_model is not None,
        "device": device
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
