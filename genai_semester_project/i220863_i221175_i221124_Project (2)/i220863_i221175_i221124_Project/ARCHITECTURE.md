# 🏗️ System Architecture & Design Overview

## High-Level System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER'S BROWSER                              │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                   index.html (Modern UI)                     │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │ Header: Logo + Status Indicator                       │  │   │
│  │  ├────────────────────────────────────────────────────────┤  │   │
│  │  │ Left: Form                │ Right: Image Gallery      │  │   │
│  │  │ ├─ Text Input             │ ├─ Generated Icons       │  │   │
│  │  │ ├─ Sliders                │ ├─ Download Buttons      │  │   │
│  │  │ └─ Generate Button        │ └─ Real-time Preview     │  │   │
│  │  ├────────────────────────────────────────────────────────┤  │   │
│  │  │ Footer: Stats + Info                                  │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                ▲                                      │
│                                │ Fetch API                           │
│                                ▼                                      │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │              Fetch API (CORS Enabled)                        │   │
│  │  POST /generate, GET /health, GET /stats                    │   │
│  │  JSON Request/Response                                       │   │
│  └──────────────────────────────────────────────────────────────┘   │
└────────────────────────┬────────────────────────────────────────────┘
                         │ HTTP REST API
                         │ (Port 8000)
                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  DOCKER CONTAINER: openmoji-api                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    FastAPI Server                            │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │ app.py - FastAPI Application                          │  │   │
│  │  │                                                        │  │   │
│  │  │  [Lifespan Events]          [API Endpoints]           │  │   │
│  │  │  ├─ Model Loading           ├─ / (info)              │  │   │
│  │  │  ├─ Health Check            ├─ /health               │  │   │
│  │  │  └─ Cleanup                 ├─ /generate ⭐          │  │   │
│  │  │                             ├─ /history              │  │   │
│  │  │  [State Management]         ├─ /stats                │  │   │
│  │  │  ├─ Model Instance          └─ /docs                 │  │   │
│  │  │  ├─ Device (GPU/CPU)                                  │  │   │
│  │  │  ├─ Generation History                                │  │   │
│  │  │  └─ Error Messages                                    │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  │                            ▼                                   │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │       Model Loading & Inference Engine                │  │   │
│  │  │                                                        │  │   │
│  │  │  PyTorch + Diffusers:                                 │  │   │
│  │  │  ├─ Load StableDiffusionXLPipeline                    │  │   │
│  │  │  ├─ Load LoRA Weights                                 │  │   │
│  │  │  ├─ Set Device (CUDA/CPU)                             │  │   │
│  │  │  ├─ Configure VAE                                     │  │   │
│  │  │  └─ Enable Optimizations                              │  │   │
│  │  │                                                        │  │   │
│  │  │  Inference Loop:                                      │  │   │
│  │  │  ├─ Tokenize Prompt                                   │  │   │
│  │  │  ├─ Generate Noise                                    │  │   │
│  │  │  ├─ Denoise (DDPM Scheduler)                         │  │   │
│  │  │  ├─ Apply LoRA Weights                                │  │   │
│  │  │  ├─ Apply Guidance Scale                              │  │   │
│  │  │  ├─ Decode Latents                                    │  │   │
│  │  │  └─ Convert to PIL Image                              │  │   │
│  │  │                                                        │  │   │
│  │  │  Optimizations:                                       │  │   │
│  │  │  ├─ FP16 Mixed Precision (GPU)                        │  │   │
│  │  │  ├─ Attention Slicing (CPU)                           │  │   │
│  │  │  ├─ Memory Efficient Attention                        │  │   │
│  │  │  ├─ VRAM Cache Management                             │  │   │
│  │  │  └─ Automated Cleanup                                 │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  │                            │                                   │   │
│  │                            ▼                                   │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │         Image Processing & Encoding                   │  │   │
│  │  │                                                        │  │   │
│  │  │  ├─ PIL Image (512x512 PNG)                            │  │   │
│  │  │  ├─ Base64 Encoding                                    │  │   │
│  │  │  ├─ JSON Serialization                                 │  │   │
│  │  │  └─ Response Package                                   │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  │                            │                                   │   │
│  │                            ▼                                   │   │
│  │  ┌────────────────────────────────────────────────────────┐  │   │
│  │  │              History & Logging                         │  │   │
│  │  │                                                        │  │   │
│  │  │  ├─ Track Generation (Background)                     │  │   │
│  │  │  ├─ Store Metadata                                     │  │   │
│  │  │  ├─ Log Errors                                         │  │   │
│  │  │  └─ Aggregate Statistics                               │  │   │
│  │  └────────────────────────────────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  [HARDWARE ACCESS]                                                  │
│  ├─ GPU (NVIDIA CUDA 11.8+): Fast inference                        │
│  │  └─ 8GB+ VRAM for model + computation                           │
│  └─ CPU: CPU-only fallback (slower)                                │
│     └─ 16GB+ RAM recommended                                        │
│                                                                      │
│  [VOLUMES]                                                          │
│  ├─ /app/OpenMoji_LoRA_model: Model files (RO)                    │
│  └─ /app/outputs: Generated images (RW)                            │
└─────────────────────────────────────────────────────────────────────┘
         ▲                                           ▼
         │                                           │
         │                HTTP (Port 8000)           │
         │                                           │
         │                   ┌───────────────────────┘
         │                   │
         ▼                   ▼
┌────────────────────────────────────────────────────────────────┐
│         DOCKER CONTAINER: openmoji-nginx (Optional)           │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  Nginx Reverse Proxy & Static File Server               │ │
│  │                                                          │ │
│  │  [Port 80]                                              │ │
│  │  ├─ Static Files: /usr/share/nginx/html/              │ │
│  │  │  └─ index.html (Served with cache headers)         │ │
│  │  │                                                      │ │
│  │  ├─ Proxy to API (backend):                           │ │
│  │  │  ├─ /generate → openmoji-api:8000/generate        │ │
│  │  │  ├─ /health → openmoji-api:8000/health            │ │
│  │  │  ├─ /stats → openmoji-api:8000/stats              │ │
│  │  │  └─ Other → openmoji-api:8000/                    │ │
│  │  │                                                      │ │
│  │  ├─ Features:                                          │ │
│  │  │  ├─ Gzip Compression                               │ │
│  │  │  ├─ Cache Headers                                  │ │
│  │  │  ├─ CORS Headers                                   │ │
│  │  │  ├─ Health Check Routing                           │ │
│  │  │  ├─ Request Logging                                │ │
│  │  │  └─ Error Page Handling                            │ │
│  │  │                                                      │ │
│  │  └─ SSL/TLS Ready (uncomment for production)          │ │
│  └──────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
         ▲
         │ HTTP (Port 80/443)
         │
         └─────────────────── User Browser


## Data Flow Diagram

### Icon Generation Flow

```
1. USER INPUT
   ├─ Prompt Text: "smiling face with heart eyes"
   ├─ Guidance Scale: 7.5
   ├─ Inference Steps: 30
   └─ Seed: Random or fixed

2. FRONTEND (index.html)
   ├─ Validate input
   ├─ Create JSON payload
   ├─ Show loading spinner
   └─ POST /generate

3. API SERVER (app.py)
   ├─ Validate Pydantic model
   ├─ Check model loaded
   ├─ Set seed/generator
   └─ Route to generation

4. INFERENCE ENGINE (PyTorch + Diffusers)
   ├─ Tokenize: "generate an OPENMOJI of {prompt}"
   ├─ Encode: Text embedding
   ├─ Initialize: Random noise tensor
   ├─ Denoise Loop (30 steps):
   │  ├─ Step 1: Very noisy prediction
   │  ├─ Step 15: Emerging details
   │  └─ Step 30: Final image
   ├─ Apply LoRA: Custom style weights
   ├─ Apply Guidance: Prompt adherence
   ├─ Decode: Latent → Image space
   └─ Output: PIL Image (512x512 PNG)

5. IMAGE PROCESSING
   ├─ Convert: PIL → Bytes
   ├─ Encode: PNG → Base64
   └─ Wrap: JSON response

6. RESPONSE TRANSMISSION
   ├─ Status: 200 OK
   ├─ Content-Type: application/json
   ├─ Payload: {"images": ["base64..."], ...}
   └─ Time: ~12 seconds (GPU)

7. FRONTEND RENDERING
   ├─ Decode: Base64 → Image
   ├─ Display: In gallery grid
   ├─ Hide: Loading spinner
   ├─ Show: Success message
   └─ Enable: Download button
```

## Component Interaction Matrix

```
┌─────────────────┬──────────┬──────────┬──────────┬──────────┐
│   Component     │ Frontend │   API    │   GPU    │ History  │
├─────────────────┼──────────┼──────────┼──────────┼──────────┤
│ Prompt Input    │    ✓     │    -     │    -     │    -     │
│ Form Validation │    ✓     │    ✓     │    -     │    -     │
│ Model Loading   │    -     │    ✓     │    ✓     │    -     │
│ Inference       │    -     │    ✓     │    ✓     │    -     │
│ Image Encoding  │    -     │    ✓     │    -     │    -     │
│ Image Display   │    ✓     │    -     │    -     │    -     │
│ Tracking        │    -     │    ✓     │    -     │    ✓     │
│ Stats Display   │    ✓     │    ✓     │    -     │    ✓     │
└─────────────────┴──────────┴──────────┴──────────┴──────────┘
```

## Request/Response Cycle Timing

```
t=0ms   ├─ User clicks "Generate"
t=10ms  ├─ JavaScript validation
t=20ms  ├─ Fetch API POST
t=50ms  ├─ Network transmission
t=100ms ├─ FastAPI receives request
t=150ms ├─ Pydantic validation
t=200ms ├─ GPU model ready
t=250ms ├─ Tokenization
t=300ms ├─ Inference starts
        │   ├─ Step 1/30 (heavy compute)
        │   ├─ Step 15/30 (midpoint)
        │   └─ Step 30/30 (final refinement)
t=12000ms├─ Inference complete (~12 seconds)
t=12050ms├─ Image encoding to PNG
t=12100ms├─ Base64 encoding
t=12150ms├─ JSON serialization
t=12200ms├─ Network transmission
t=12250ms├─ Frontend receives response
t=12300ms├─ Image decoding
t=12350ms├─ DOM update & rendering
t=12400ms└─ User sees result ✓

Total Latency: ~12.4 seconds (GPU)
```

## Memory Architecture

```
HOST MEMORY (16GB+ recommended)
├─ OS & System: ~2GB
├─ Python Runtime: ~500MB
├─ FastAPI Server: ~100MB
├─ Temporary Buffers: ~1GB (variable)
└─ Available for Model: ~12GB+

GPU MEMORY (8GB+ VRAM recommended)
├─ Model Weights: ~3.5GB
│  ├─ Text Encoder: ~1GB
│  ├─ VAE: ~0.8GB
│  ├─ UNet + LoRA: ~1.7GB
│  └─ Scheduler: ~0.1GB
├─ Computation Cache: ~2GB
│  ├─ Latent Tensors: ~1GB
│  ├─ Attention Maps: ~0.7GB
│  └─ Temporary: ~0.3GB
└─ Available: ~0.5GB margin

Inference Memory Timeline:
├─ Load: Model → GPU (3.5GB)
├─ Step 1: Allocate working memory (+2GB)
├─ Step 2-29: Reuse same working memory
├─ Step 30: Final cleanup
└─ Output: Convert to PIL (~50MB)
```

## Error Handling Flow

```
┌─ Input Error (Frontend)
│  ├─ Empty prompt → Show alert
│  ├─ Invalid range → Disable controls
│  └─ Network error → Show connection error

├─ API Error
│  ├─ Model not loaded → Status 503
│  ├─ Invalid request → Status 400
│  ├─ Generation failed → Status 500
│  └─ Timeout → Status 504

├─ GPU Error
│  ├─ Out of memory → Fallback to CPU
│  ├─ Device unavailable → Show warning
│  └─ Computation error → Retry with lower steps

└─ Response Error
   ├─ Parse error → Reload page
   ├─ Image decode error → Show placeholder
   └─ Download error → Copy base64 URL
```

## Security Layers

```
FRONTEND
├─ Input validation
├─ Length checking
└─ XSS prevention

API SERVER
├─ Pydantic validation
├─ Type checking
├─ Range validation
├─ Timeout protection
├─ Resource limits
└─ Error message sanitization

NGINX (Optional)
├─ Rate limiting
├─ IP whitelisting
├─ DDoS protection
├─ Request size limits
└─ SSL/TLS encryption

INFRASTRUCTURE
├─ Container isolation
├─ Volume isolation
├─ Network isolation
└─ GPU memory isolation
```

## Scalability Architecture

```
Single Instance (Current)
┌──────────────────┐
│  Nginx (Port 80) │
└─────────┬────────┘
          │
    ┌─────▼─────┐
    │  FastAPI  │
    │ + PyTorch │
    └─────┬─────┘
          │
    ┌─────▼─────┐
    │  SDXL GPU │
    │   Model   │
    └───────────┘

Multi-Instance (Horizontal Scaling)
┌───────────────────────────────┐
│  Load Balancer (Nginx)        │
└───────────┬─────────┬─────────┘
            │         │
    ┌───────▼─┐   ┌──▼────────┐
    │ API #1  │   │  API #2   │
    │ +GPU #1 │   │ +GPU #2   │
    └─────────┘   └───────────┘

    Request Distribution:
    ├─ Round-robin across instances
    ├─ GPU-affinity for memory cache
    └─ Session persistence (optional)
```

---

## Configuration Hierarchy

```
Docker Compose
    ├─ Container env vars
    ├─ Volume mounts
    └─ Network settings
        ├─ API Container
        │  └─ app.py CONFIG dict
        │     └─ Overridable via .env
        ├─ Nginx Container
        │  └─ nginx.conf settings
        └─ Frontend
           └─ index.html API_BASE_URL

Priority Order (highest to lowest):
1. Environment Variables (.env)
2. Runtime Arguments (--port, --host)
3. CONFIG dict (app.py)
4. Config file (nginx.conf)
5. Defaults
```

---

This architecture ensures:
✅ **Scalability** - Can handle multiple concurrent requests
✅ **Reliability** - Error handling at each layer
✅ **Performance** - GPU optimization and async handling
✅ **Security** - Input validation and isolation
✅ **Maintainability** - Clean separation of concerns
