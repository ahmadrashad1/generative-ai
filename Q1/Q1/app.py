import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import io
import base64
import os
from flask import Flask, request, render_template, jsonify
import numpy as np
import cv2

# Your model architectures (correct - same as training)
# ====================
# Generator (U-Net style)
# ====================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1)]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2))
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)

class DeconvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True)
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)

class GeneratorUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.down1 = ConvBlock(in_channels, 64, normalize=False)
        self.down2 = ConvBlock(64, 128)
        self.down3 = ConvBlock(128, 256)
        self.down4 = ConvBlock(256, 512)
        self.down5 = ConvBlock(512, 512)
        self.up1 = DeconvBlock(512, 512, dropout=0.5)
        self.up2 = DeconvBlock(1024, 256)
        self.up3 = DeconvBlock(512, 128)
        self.up4 = DeconvBlock(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        u1 = self.up1(d5)
        u2 = self.up2(torch.cat([u1, d4], 1))
        u3 = self.up3(torch.cat([u2, d3], 1))
        u4 = self.up4(torch.cat([u3, d2], 1))
        return self.final(torch.cat([u4, d1], 1))

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize models (only generators needed)
G_AB = GeneratorUNet().to(device)  # photo → sketch
G_BA = GeneratorUNet().to(device)  # sketch → photo

# Load trained models
def load_models():
    """Load the trained generator models"""
    try:
        G_AB.load_state_dict(torch.load('models/photo2sketch_epoch21.pth', map_location=device))
        G_BA.load_state_dict(torch.load('models/sketch2photo_epoch21.pth', map_location=device))
        print("All models loaded successfully!")
    except Exception as e:
        print(f"Error loading models: {e}")
        # Try alternative naming
        try:
            G_AB.load_state_dict(torch.load('photo2sketch_epoch21.pth', map_location=device))
            G_BA.load_state_dict(torch.load('sketch2photo_epoch21.pth', map_location=device))
            print("Models loaded from alternative paths!")
        except Exception as e2:
            print(f"Could not load models: {e2}")

# Use the same image size as your training (128x128)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Match your training size
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

reverse_transform = transforms.Compose([
    transforms.Normalize((-1, -1, -1), (2, 2, 2)),
    transforms.ToPILImage()
])

def classify_image_heuristic(image_tensor):
    """
    Use heuristic methods to determine if image is real face or sketch
    """
    # Convert tensor to numpy for analysis
    image_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    image_np = (image_np * 127.5 + 127.5).astype(np.uint8)
    
    # Convert to grayscale
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Calculate edge density using Canny
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    
    # Calculate color variance
    color_variance = np.var(image_np)
    
    # Calculate brightness (sketches are often brighter/more uniform)
    brightness = np.mean(gray)
    brightness_variance = np.var(gray)
    
    print(f"Edge density: {edge_density:.4f}")
    print(f"Color variance: {color_variance:.4f}")
    print(f"Brightness: {brightness:.4f}")
    print(f"Brightness variance: {brightness_variance:.4f}")
    
    # Heuristic: Sketches have high edge density, lower color variance, often higher brightness
    sketch_score = edge_density * 0.4 + (1 - min(color_variance / 5000, 1)) * 0.3 + (brightness / 255) * 0.3
    real_face_score = (1 - edge_density) * 0.4 + min(color_variance / 5000, 1) * 0.3 + (1 - brightness / 255) * 0.3
    
    # Normalize scores
    total = sketch_score + real_face_score
    sketch_score /= total
    real_face_score /= total
    
    if sketch_score > real_face_score:
        return 'sketch', real_face_score, sketch_score
    else:
        return 'real_face', real_face_score, sketch_score

def preprocess_image(image):
    """Preprocess image for model inference"""
    if isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    original_size = image.size
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor, original_size

def postprocess_image(tensor, original_size):
    """Convert model output back to image"""
    image = reverse_transform(tensor.squeeze(0).cpu())
    image = image.resize(original_size, Image.Resampling.LANCZOS)
    return image

def image_to_base64(image):
    """Convert PIL image to base64 string"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and conversion"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read and preprocess image
        image_data = file.read()
        image_tensor, original_size = preprocess_image(image_data)
        
        # Use heuristic to classify image (since discriminators are conditional)
        image_type, real_score, sketch_score = classify_image_heuristic(image_tensor)
        print(f"Image classified as: {image_type}")
        
        # Perform conversion based on classification
        with torch.no_grad():
            if image_type == 'sketch':
                # Convert sketch to real face
                converted_tensor = G_BA(image_tensor)
                conversion_type = "sketch_to_face"
            else:
                # Convert real face to sketch
                converted_tensor = G_AB(image_tensor)
                conversion_type = "face_to_sketch"
        
        # Post-process images
        original_image = Image.open(io.BytesIO(image_data)).convert('RGB')
        converted_image = postprocess_image(converted_tensor, original_size)
        
        # Convert to base64 for display
        original_b64 = image_to_base64(original_image)
        converted_b64 = image_to_base64(converted_image)
        
        return jsonify({
            'success': True,
            'conversion_type': conversion_type,
            'image_type': image_type,
            'classification_scores': {
                'real_face_score': real_score,
                'sketch_score': sketch_score
            },
            'original_image': original_b64,
            'converted_image': converted_b64
        })
        
    except Exception as e:
        print(f"Error in upload: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/camera', methods=['POST'])
def process_camera():
    """Handle camera capture and conversion"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data received'}), 400
        
        print("Received camera request")
        
        # Extract base64 image data
        image_data = data['image'].split(',')[1]  # Remove data URL prefix
        image_bytes = base64.b64decode(image_data)
        
        # Process image
        image_tensor, original_size = preprocess_image(image_bytes)
        
        # Use heuristic to classify image
        image_type, real_score, sketch_score = classify_image_heuristic(image_tensor)
        print(f"Camera image classified as: {image_type}")
        
        # Perform conversion
        with torch.no_grad():
            if image_type == 'sketch':
                converted_tensor = G_BA(image_tensor)
                conversion_type = "sketch_to_face"
            else:
                converted_tensor = G_AB(image_tensor)
                conversion_type = "face_to_sketch"
        
        # Post-process and convert to base64
        converted_image = postprocess_image(converted_tensor, original_size)
        converted_b64 = image_to_base64(converted_image)
        
        print("Camera conversion successful")
        
        return jsonify({
            'success': True,
            'conversion_type': conversion_type,
            'image_type': image_type,
            'classification_scores': {
                'real_face_score': real_score,
                'sketch_score': sketch_score
            },
            'converted_image': converted_b64
        })
        
    except Exception as e:
        print(f"Error in camera: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy', 
        'device': str(device),
        'models_loaded': all(param.requires_grad for param in G_AB.parameters())
    })

if __name__ == '__main__':
    # Load models when starting the app
    load_models()
    
    # Set models to evaluation mode
    G_AB.eval()
    G_BA.eval()
    
    print(f"Running on device: {device}")
    print("Flask app started. Visit http://localhost:5000")
    print("Available routes: /, /upload, /camera, /health")
    
    app.run(debug=True, host='0.0.0.0', port=5000)