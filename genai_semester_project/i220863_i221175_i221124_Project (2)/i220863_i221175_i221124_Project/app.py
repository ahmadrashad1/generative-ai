"""
Professional FastAPI backend for OpenMoji Icon Generation
Supports both SD1.5 and SDXL LoRA DreamBooth models
"""

import torch
import io
import base64
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, List, Dict
from datetime import datetime
import json

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn

from diffusers import StableDiffusionXLPipeline
from PIL import Image

# ================================================================
# Configuration
# ================================================================

MODELS_CONFIG = {
    "sdxl": {
        "name": "SDXL 1.0",
        "path": "./SDXL_LoRA_model",
        "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "default_steps": 30,
    },
    "sd15": {
        "name": "Stable Diffusion 1.5",
        "path": "./SD15_LoRA_model",
        "base_model": "runwayml/stable-diffusion-v1-5",
        "default_steps": 50,
    }
}

CONFIG = {
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "DEFAULT_GUIDANCE_SCALE": 7.5,
    "MAX_IMAGES_PER_REQUEST": 4,
    "GENERATION_TIMEOUT": 120,
}

# ================================================================
# Global State
# ================================================================

class AppState:
    def __init__(self):
        self.pipelines: Dict[str, any] = {"sdxl": None, "sd15": None}
        self.current_model = "sdxl"
        self.device = CONFIG["DEVICE"]
        self.generation_history = []
        self.is_loading = False
        self.error_message = None
    
    def add_to_history(self, prompt: str, image_path: str, model: str):
        """Track generation history for analytics"""
        self.generation_history.append({
            "timestamp": datetime.now().isoformat(),
            "prompt": prompt,
            "image_path": image_path,
            "model": model
        })

app_state = AppState()

# ================================================================
# Lifespan Events
# ================================================================

def load_model(model_type: str):
    """Load a specific model"""
    try:
        print(f"Loading {MODELS_CONFIG[model_type]['name']} model...")
        model_config = MODELS_CONFIG[model_type]
        model_path = Path(model_config["path"])
        lora_weights = model_path / "pytorch_lora_weights.safetensors"
        
        if not model_path.exists():
            print(f"⚠️  Model directory not found: {model_path}")
            return None
        
        if model_type == "sdxl":
            pipeline = StableDiffusionXLPipeline.from_pretrained(
                model_config["base_model"],
                torch_dtype=torch.float16 if app_state.device == "cuda" else torch.float32,
                variant="fp16" if app_state.device == "cuda" else None,
            )
        else:  # sd15
            # Lazy import to avoid loading heavy dependencies upfront
            from diffusers import StableDiffusionPipeline
            pipeline = StableDiffusionPipeline.from_pretrained(
                model_config["base_model"],
                torch_dtype=torch.float16 if app_state.device == "cuda" else torch.float32,
            )
        
        if lora_weights.exists():
            print(f"Loading LoRA weights from {lora_weights}...")
            pipeline.unet.load_attn_procs(str(lora_weights))
        
        pipeline = pipeline.to(app_state.device)
        
        if app_state.device == "cpu":
            pipeline.enable_attention_slicing()
        
        print(f"✓ {MODELS_CONFIG[model_type]['name']} model loaded!")
        return pipeline
        
    except Exception as e:
        print(f"✗ Error loading {model_type} model: {e}")
        return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    print("🚀 Starting up...")
    print("✓ API Ready - Models will load on first use")
    
    yield  # Server runs here
    
    # Cleanup
    print("🛑 Shutting down...")
    for model_type in ["sdxl", "sd15"]:
        if app_state.pipelines[model_type] is not None:
            del app_state.pipelines[model_type]
    torch.cuda.empty_cache()
    print("✓ Cleanup complete")

# ================================================================
# FastAPI App
# ================================================================

app = FastAPI(
    title="OpenMoji Icon Generator API",
    description="Professional API for generating custom icons using SDXL LoRA DreamBooth",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================================================
# Request/Response Models
# ================================================================

class GenerationRequest(BaseModel):
    """Icon generation request"""
    prompt: str = Field(..., min_length=1, max_length=500, description="Description of the icon to generate")
    model: str = Field(default="sdxl", description="Model to use: 'sdxl' or 'sd15'")
    num_images: int = Field(default=1, ge=1, le=CONFIG["MAX_IMAGES_PER_REQUEST"], description="Number of variations to generate")
    guidance_scale: float = Field(default=CONFIG["DEFAULT_GUIDANCE_SCALE"], ge=1.0, le=20.0, description="Guidance scale for generation")
    num_inference_steps: Optional[int] = Field(default=None, ge=10, le=100, description="Number of inference steps")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")

class GenerationResponse(BaseModel):
    """Icon generation response"""
    success: bool
    prompt: str
    images: List[str]  # Base64 encoded images
    num_images: int
    generation_time: float
    model_type: str = "SDXL LoRA DreamBooth"
    device: str

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    models_available: dict
    current_model: str
    device: str
    memory_usage: Optional[dict] = None

# ================================================================
# API Endpoints
# ================================================================

@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": "OpenMoji Icon Generator API",
        "version": "1.0.0",
        "description": "Generate custom icons from text descriptions using AI",
        "endpoints": {
            "health": "/health",
            "generate": "/generate",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status"""
    memory_info = None
    
    if app_state.device == "cuda":
        try:
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_cached = torch.cuda.memory_reserved() / 1024**3  # GB
            memory_info = {
                "allocated_gb": round(memory_allocated, 2),
                "cached_gb": round(memory_cached, 2),
            }
        except:
            pass
    
    models_available = {
        "sdxl": Path(MODELS_CONFIG["sdxl"]["path"]).exists(),
        "sd15": Path(MODELS_CONFIG["sd15"]["path"]).exists(),
    }
    
    return HealthResponse(
        status="ready",  # Always ready since we load on-demand
        models_available=models_available,
        current_model=app_state.current_model,
        device=app_state.device.upper(),
        memory_usage=memory_info
    )

@app.post("/generate", response_model=GenerationResponse, tags=["Generation"])
async def generate_icons(request: GenerationRequest, background_tasks: BackgroundTasks):
    """
    Generate icons from text description
    
    The endpoint accepts a text prompt and generates corresponding icons.
    Returns base64-encoded PNG images ready for display in web browsers.
    """
    import time
    
    # Validate model selection
    if request.model not in ["sdxl", "sd15"]:
        raise HTTPException(status_code=400, detail="Invalid model. Choose 'sdxl' or 'sd15'")
    
    # Load model if not already loaded
    if app_state.pipelines[request.model] is None:
        print(f"Loading {MODELS_CONFIG[request.model]['name']} model on first use...")
        app_state.pipelines[request.model] = load_model(request.model)
    
    # Check if model loaded successfully
    pipeline = app_state.pipelines[request.model]
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"{MODELS_CONFIG[request.model]['name']} model could not be loaded. Ensure model weights are at {MODELS_CONFIG[request.model]['path']}/pytorch_lora_weights.safetensors"
        )
    
    try:
        start_time = time.time()
        
        # Prepare prompt with model-specific prefix
        prompt = f"generate an OPENMOJI of {request.prompt}"
        
        # Use model-specific default steps if not provided
        num_steps = request.num_inference_steps or MODELS_CONFIG[request.model]["default_steps"]
        
        # Generate seed if not provided
        seed = request.seed if request.seed is not None else torch.seed()
        generator = torch.Generator(app_state.device).manual_seed(seed)
        
        # Generate images
        images_base64 = []
        
        for i in range(request.num_images):
            print(f"Generating image {i+1}/{request.num_images} with {request.model.upper()}...")
            
            with torch.no_grad():
                result = pipeline(
                    prompt=prompt,
                    num_inference_steps=num_steps,
                    guidance_scale=request.guidance_scale,
                    generator=generator,
                )
            
            image = result.images[0]
            
            # Convert PIL image to base64
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            images_base64.append(img_base64)
            
            # Clear VRAM between generations
            if app_state.device == "cuda":
                torch.cuda.empty_cache()
        
        generation_time = time.time() - start_time
        
        # Track in history (non-blocking)
        background_tasks.add_task(
            app_state.add_to_history,
            request.prompt,
            f"generated_{int(time.time())}.png",
            request.model
        )
        
        return GenerationResponse(
            success=True,
            prompt=request.prompt,
            images=images_base64,
            num_images=len(images_base64),
            generation_time=round(generation_time, 2),
            model_type=MODELS_CONFIG[request.model]["name"],
            device=app_state.device.upper()
        )
    
    except Exception as e:
        print(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/history", tags=["History"])
async def get_history(limit: int = 50):
    """Get recent generation history"""
    return {
        "total": len(app_state.generation_history),
        "recent": app_state.generation_history[-limit:] if limit > 0 else app_state.generation_history
    }

@app.get("/stats", tags=["Info"])
async def get_statistics():
    """Get generation statistics"""
    history = app_state.generation_history
    
    return {
        "total_generations": len(history),
        "unique_prompts": len(set(h["prompt"] for h in history)),
        "device": app_state.device.upper(),
        "model_path": CONFIG["MODEL_PATH"],
    }

# ================================================================
# Error Handlers
# ================================================================

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    print(f"""
    ╔════════════════════════════════════════════════════════════╗
    ║       OpenMoji Icon Generator API                          ║
    ║       Device: {app_state.device.upper():42}║
    ║       http://localhost:8000                                ║
    ║       Docs: http://localhost:8000/docs                    ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
