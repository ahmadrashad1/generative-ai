import torch
from pathlib import Path
import zipfile
import os
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ================================================================
# 1. UNZIP ALL MODELS
# ================================================================

def unzip_all_models(models_dir="models"):
    """Unzip all model zip files in a directory"""
    models_dir = Path(models_dir)
    models_dir.mkdir(exist_ok=True)
    
    print("Looking for model zip files...")
    model_paths = []
    
    # Find all zip files
    zip_files = list(models_dir.glob("*.zip"))
    
    for zip_path in zip_files:
        print(f"Unzipping: {zip_path.name}")
        extract_path = models_dir / zip_path.stem
        extract_path.mkdir(exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        
        model_paths.append(extract_path)
        print(f"  → Extracted to: {extract_path}")
    
    return model_paths

# ================================================================
# 2. LOAD ALL MODELS
# ================================================================

class ModelLoader:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.models = {}
        print(f"Using device: {device}")
    
    def load_sd15_model(self, model_folder, model_name):
        """Load SD 1.5 model with LoRA"""
        from diffusers import StableDiffusionPipeline
        
        print(f"Loading SD 1.5 model: {model_name}")
        
        # Load base model
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            safety_checker=None,
        )
        
        # Load LoRA weights
        lora_path = Path(model_folder) / "pytorch_lora_weights.safetensors"
        if lora_path.exists():
            pipe.unet.load_attn_procs(str(lora_path))
        else:
            # Try alternative paths
            for f in Path(model_folder).glob("*.safetensors"):
                if "lora" in f.name.lower():
                    pipe.unet.load_attn_procs(str(f))
                    break
        
        pipe = pipe.to(self.device)
        
        # Enable optimizations if on CPU
        if self.device == "cpu":
            pipe.enable_attention_slicing()
        
        return {"pipeline": pipe, "type": "SD15", "name": model_name}
    
    def load_sdxl_model(self, model_folder, model_name):
        """Load SDXL model with LoRA"""
        from diffusers import StableDiffusionXLPipeline
        
        print(f"Loading SDXL model: {model_name}")
        
        # Load base model
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
        )
        
        # Load LoRA weights
        lora_path = Path(model_folder) / "pytorch_lora_weights.safetensors"
        if lora_path.exists():
            pipe.unet.load_attn_procs(str(lora_path))
        else:
            # Try alternative paths
            for f in Path(model_folder).glob("*.safetensors"):
                if "lora" in f.name.lower():
                    pipe.unet.load_attn_procs(str(f))
                    break
        
        pipe = pipe.to(self.device)
        
        # Enable optimizations if on CPU
        if self.device == "cpu":
            pipe.enable_attention_slicing()
        
        return {"pipeline": pipe, "type": "SDXL", "name": model_name}
    
    def load_all_models(self, model_folders):
        """Load all models from folders"""
        for i, folder in enumerate(model_folders):
            model_name = folder.stem
            
            # Determine model type based on folder name or contents
            if "sdxl" in model_name.lower() or "SDXL" in model_name:
                self.models[f"model_{i+1}"] = self.load_sdxl_model(folder, model_name)
            else:
                self.models[f"model_{i+1}"] = self.load_sd15_model(folder, model_name)
        
        print(f"\n✓ Loaded {len(self.models)} models")
        for key, model in self.models.items():
            print(f"  {key}: {model['name']} ({model['type']})")

# ================================================================
# 3. INFERENCE WITH ALL MODELS
# ================================================================

class MultiModelInference:
    def __init__(self, model_loader):
        self.models = model_loader.models
        self.device = model_loader.device
    
    def generate_with_all(self, prompt, output_dir="outputs", seed=42):
        """Generate images with all models using the same prompt"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"PROMPT: {prompt}")
        print(f"Generating with {len(self.models)} models...")
        print('='*60)
        
        images = []
        
        for model_key, model_info in tqdm(self.models.items(), desc="Generating"):
            pipeline = model_info["pipeline"]
            model_type = model_info["type"]
            model_name = model_info["name"]
            
            print(f"\n[{model_key}] {model_name} ({model_type})...")
            
            try:
                # Adjust parameters based on model type
                if model_type == "SDXL":
                    steps = 40 if self.device == "cuda" else 25
                else:  # SD 1.5
                    steps = 30 if self.device == "cuda" else 20
                
                generator = torch.Generator(self.device).manual_seed(seed)
                
                # Generate image
                image = pipeline(
                    prompt,
                    num_inference_steps=steps,
                    guidance_scale=7.5,
                    generator=generator,
                ).images[0]
                
                # Save image
                filename = f"{model_key}_{model_name.replace(' ', '_')}.png"
                save_path = output_dir / filename
                image.save(save_path)
                
                images.append({
                    "model": model_key,
                    "name": model_name,
                    "type": model_type,
                    "image": image,
                    "path": save_path
                })
                
                print(f"  ✓ Saved to: {save_path}")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
        
        return images
    
    def display_comparison(self, images, prompt):
        """Display all generated images in a grid"""
        n = len(images)
        cols = 3
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        axes = axes.flatten() if n > 1 else [axes]
        
        for idx, item in enumerate(images):
            ax = axes[idx]
            ax.imshow(item["image"])
            ax.set_title(f"{item['model']}: {item['name']}\n({item['type']})", fontsize=10)
            ax.axis('off')
        
        # Hide empty subplots
        for idx in range(len(images), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f"Prompt: {prompt}", fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig("comparison_grid.png", dpi=150, bbox_inches='tight')
        plt.show()

# ================================================================
# 4. MAIN EXECUTION
# ================================================================

def main():
    # Step 1: Unzip models
    print("Step 1: Unzipping models...")
    model_folders = unzip_all_models("models")  # Put your zip files in a 'models' folder
    
    if not model_folders:
        print("No models found! Please put your model zip files in a 'models' folder.")
        return
    
    # Step 2: Load all models
    print("\nStep 2: Loading models...")
    loader = ModelLoader(device="cuda" if torch.cuda.is_available() else "cpu")
    loader.load_all_models(model_folders)
    
    # Step 3: Run inference
    print("\nStep 3: Running inference...")
    inference = MultiModelInference(loader)
    
    # Get user prompt
    prompt = input("\nEnter your prompt (or press Enter for default): ").strip()
    if not prompt:
        prompt = "generate an OPENMOJI of smiling face with heart eyes"
        print(f"Using default prompt: {prompt}")
    
    # Generate with all models
    images = inference.generate_with_all(prompt)
    
    # Display comparison
    if images:
        inference.display_comparison(images, prompt)
        
        # Print summary
        print(f"\n{'='*60}")
        print("SUMMARY:")
        print(f"Prompt: {prompt}")
        print(f"Generated {len(images)} images")
        print(f"Output folder: outputs/")
        print(f"Comparison grid: comparison_grid.png")
        print('='*60)
    else:
        print("No images were generated!")

# ================================================================
# 5. RUN
# ================================================================

if __name__ == "__main__":
    main()