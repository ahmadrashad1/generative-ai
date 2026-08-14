from flask import Flask, render_template, request, redirect, url_for, send_from_directory, abort
import torch
from torchvision import transforms
from PIL import Image
import os
from werkzeug.utils import secure_filename
import torch.nn as nn

# --- Flask setup ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# --- Ensure folders exist ---
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# --- Load model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load both models if available
models = {}
# model base names (prefixes) to look for — will match files like 'photo2sketch_epoch21.pth'
model_files = {
    'photo2sketch': 'photo2sketch',
    'sketch2photo': 'sketch2photo'
}

# Keep track of the actual filenames found for each model key (or None)
found_model_filenames = {k: None for k in model_files}
model_status = {k: 'not_found' for k in model_files}  # 'loaded', 'state_dict', 'failed', 'not_found'


# Simple wrapper so state-dict keys like 'down1.block.0.weight' exist
class Block(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.block = nn.Sequential(layer)

    def forward(self, x):
        return self.block(x)


class UNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        # encoder
        self.down1 = Block(nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1, bias=True))
        self.down2 = Block(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=True))
        self.down3 = Block(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=True))
        self.down4 = Block(nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=True))
        self.down5 = Block(nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1, bias=True))

        # decoder (transpose conv). Naming matches state dict: up1..up4, final
        self.up1 = Block(nn.ConvTranspose2d(512, 512, kernel_size=4, stride=2, padding=1, bias=True))
        self.up2 = Block(nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=2, padding=1, bias=True))
        self.up3 = Block(nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1, bias=True))
        self.up4 = Block(nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1, bias=True))
        self.final = Block(nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1, bias=True))

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)

        u1 = self.up1(d5)
        u2 = self.up2(torch.cat([u1, d4], dim=1))
        u3 = self.up3(torch.cat([u2, d3], dim=1))
        u4 = self.up4(torch.cat([u3, d2], dim=1))
        out = self.final(torch.cat([u4, d1], dim=1))
        return out
model_status = {k: 'not_found' for k in model_files}  # 'loaded', 'state_dict', 'failed', 'not_found'

# Path where the user placed .pth files. Use the app folder (flask-ui) as requested.
APP_DIR = os.path.dirname(os.path.abspath(__file__))

def discover_and_load_models():
    """Discover .pth files by prefix in APP_DIR first, then in models/; load them into `models` dict."""
    for key, prefix in model_files.items():
        # search app dir for matching .pth files
        matched = []
        for fname in os.listdir(APP_DIR):
            if fname.startswith(prefix) and fname.endswith('.pth'):
                matched.append(os.path.join(APP_DIR, fname))

        # fallback to models/ subfolder
        models_subdir = os.path.join(APP_DIR, 'models')
        if not matched and os.path.isdir(models_subdir):
            for fname in os.listdir(models_subdir):
                if fname.startswith(prefix) and fname.endswith('.pth'):
                    matched.append(os.path.join(models_subdir, fname))

        if matched:
            # if multiple matches, pick the most recent file
            matched.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            path = matched[0]
            try:
                ckpt = torch.load(path, map_location=device)
                # If the saved object is a state_dict (OrderedDict), it won't have eval()
                if isinstance(ckpt, dict):
                    # If dict contains nested key like 'state_dict', extract it
                    if 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
                        state = ckpt['state_dict']
                    else:
                        # assume ckpt itself is the state_dict
                        state = ckpt

                    # try to instantiate a compatible generator and load
                    try:
                        # some keys in the checkpoint use slightly different naming for 'final'
                        # normalize keys so they match our UNetGenerator attribute names
                        normalized = {}
                        for k, v in state.items():
                            nk = k
                            if k.startswith('final.0.'):
                                nk = k.replace('final.0.', 'final.block.0.')
                            normalized[nk] = v

                        gen = UNetGenerator()
                        gen.load_state_dict(normalized)
                        gen.to(device)
                        gen.eval()
                        models[key] = gen
                        model_status[key] = 'loaded'
                        found_model_filenames[key] = os.path.basename(path)
                        print(f"Loaded state_dict into UNetGenerator for {key} from {path}")
                    except Exception as inner_e:
                        # couldn't load into our generator; mark as state_dict but keep filename
                        print(f"Found state_dict for {key} at {path} but failed to load into UNetGenerator: {inner_e}")
                        models[key] = None
                        model_status[key] = 'state_dict'
                        found_model_filenames[key] = os.path.basename(path)
                else:
                    # saved full model object
                    m = ckpt
                    m.eval()
                    models[key] = m
                    model_status[key] = 'loaded'
                    found_model_filenames[key] = os.path.basename(path)
                    print(f"Loaded model for {key} from {path}")
            except Exception as e:
                print(f"Failed to load {path}: {e}")
                models[key] = None
                model_status[key] = 'failed'
                found_model_filenames[key] = os.path.basename(path)
        else:
            print(f"Model file not found for prefix: {prefix}")
            models[key] = None
            found_model_filenames[key] = None
            model_status[key] = 'not_found'


# Run discovery at startup
discover_and_load_models()

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Also check for models placed directly in the app folder; prefer those if present.
def find_local_models():
    found = {}
    for key, fname in model_files.items():
        prefix = fname
        # find any file in APP_DIR or models/ that starts with the prefix
        matched_file = None
        for candidate in os.listdir(APP_DIR):
            if candidate.startswith(prefix) and candidate.endswith('.pth'):
                matched_file = os.path.join(APP_DIR, candidate)
                break
        if matched_file is None:
            models_folder_path = os.path.join(APP_DIR, 'models')
            if os.path.isdir(models_folder_path):
                for candidate in os.listdir(models_folder_path):
                    if candidate.startswith(prefix) and candidate.endswith('.pth'):
                        matched_file = os.path.join(models_folder_path, candidate)
                        break

        if matched_file:
            stat = os.stat(matched_file)
            # store using actual filename as key so listing shows the true file
            found[os.path.basename(matched_file)] = {
                'path': matched_file,
                'size': stat.st_size,
                'mtime': stat.st_mtime,
                'found_in': 'app' if matched_file.startswith(APP_DIR) else 'models'
            }
        else:
            # no file found for this prefix
            found[prefix] = None
    return found


# Route to list model files as-is on the web page
@app.route('/models')
def list_models():
    models_info = find_local_models()
    # Build a simple HTML response showing filenames, size and a download link
    parts = ["<html><head><title>Available .pth models</title></head><body>"]
    parts.append('<h1>Available .pth models (raw files)</h1>')
    parts.append('<ul>')
    for fname, info in models_info.items():
        display_name = fname
        if info is None:
            parts.append(f"<li>{display_name} — <strong>Not found</strong></li>")
        else:
            size_kb = info['size'] / 1024.0
            # use actual filename in the download link
            parts.append(
                f"<li>{display_name} — {size_kb:.1f} KB — located in <em>{info['found_in']}</em> — "
                f"<a href=\"/models/download/{display_name}\">Download / View</a></li>"
            )
    parts.append('</ul>')
    parts.append('<p><a href="/">Back to Home</a></p>')
    parts.append('</body></html>')
    return '\n'.join(parts)


# Route to serve raw model files for download/viewing
@app.route('/models/download/<path:filename>')
def download_model(filename):
    # allow any discovered model filename (check it exists in app dir or models/)
    local_path = os.path.join(APP_DIR, filename)
    models_sub = os.path.join(APP_DIR, 'models')

    if os.path.exists(local_path):
        return send_from_directory(APP_DIR, filename, as_attachment=True)
    sub_path = os.path.join(models_sub, filename)
    if os.path.exists(sub_path):
        return send_from_directory(models_sub, filename, as_attachment=True)

    abort(404)


# --- Inference function ---
def generate_image(img_path, output_path, model_key='photo2sketch'):
    img = Image.open(img_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)

    generator = models.get(model_key)
    if generator is None:
        raise RuntimeError(f"Model '{model_key}' is not loaded. Check 'models/' directory.")

    with torch.no_grad():
        output_tensor = generator(input_tensor)

    # If model outputs a tuple (some nets do), try to get the tensor
    if isinstance(output_tensor, (list, tuple)):
        output_tensor = output_tensor[0]

    output_image = output_tensor.squeeze(0).cpu()
    output_image = (output_image * 0.5 + 0.5)  # Denormalize from [-1,1] to [0,1]
    output_image = transforms.ToPILImage()(output_image.clamp(0, 1))
    output_image.save(output_path)

# --- Routes ---
@app.route('/')
def index():
    # Build UI model info from discovered filenames and status
    ui_models = []
    for key, prefix in model_files.items():
        fname = found_model_filenames.get(key)
        found = fname is not None
        loaded_flag = models.get(key) is not None
        status = model_status.get(key, 'not_found')
        size = None
        found_in = None
        if fname:
            # check app dir first
            p_app = os.path.join(APP_DIR, fname)
            if os.path.exists(p_app):
                stat = os.stat(p_app)
                size = stat.st_size
                found_in = 'app'
            else:
                p_sub = os.path.join(APP_DIR, 'models', fname)
                if os.path.exists(p_sub):
                    stat = os.stat(p_sub)
                    size = stat.st_size
                    found_in = 'models'

        ui_models.append({
            'key': key,
            'filename': fname or prefix,
            'found': found,
            'found_in': found_in,
            'size': size,
            'loaded': loaded_flag,
            'state_dict': (status == 'state_dict'),
            'failed': (status == 'failed')
        })

    return render_template('index.html', models=ui_models)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        # Determine which model to use
        model_key = request.form.get('model', 'photo2sketch')
        conv_names = {'photo2sketch': 'Photo → Sketch', 'sketch2photo': 'Sketch → Photo'}

        # Generate result
        result_path = os.path.join(app.config['RESULT_FOLDER'], 'result_' + filename)
        try:
            generate_image(file_path, result_path, model_key=model_key)
        except Exception as e:
            return f"Error during generation: {e}", 500

        return render_template('result.html', 
                               input_image=url_for('static', filename='uploads/' + filename),
                               output_image=url_for('static', filename='results/' + 'result_' + filename),
                               conversion_name=conv_names.get(model_key, model_key))
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True)
