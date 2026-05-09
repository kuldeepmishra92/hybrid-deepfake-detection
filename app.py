"""
Deepfake Detection System — Gradio UI
Model: Hybrid XceptionNet + ViT
Classes: Real | AI Generated | Deepfake
Author: Kuldeep Mishra | IIIT Lucknow
"""

import gradio as gr
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import numpy as np
import cv2
from PIL import Image
import json
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_PATH  = r"D:\deepfake_3class\saved_model\final_model.pth"
CONFIG_PATH = r"D:\deepfake_3class\saved_model\model_config.json"
IMG_SIZE    = 224
CLASSES     = ['ai_generated', 'deepfake', 'real']
LABELS      = {
    'ai_generated': '🤖 AI Generated',
    'deepfake'    : '👤 Deepfake',
    'real'        : '✅ Real'
}
COLORS = {
    'ai_generated': '#f59e0b',
    'deepfake'    : '#ef4444',
    'real'        : '#10b981'
}
TEMPERATURE = 2.5   # softens overconfident predictions

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── MODEL ─────────────────────────────────────────────────────────────────────
class HybridModel(nn.Module):
    def __init__(self, num_classes=3):
        super(HybridModel, self).__init__()
        self.xception = timm.create_model('legacy_xception', pretrained=False)
        self.xception.fc = nn.Identity()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=False)
        self.vit.head = nn.Identity()
        self.fusion = nn.Sequential(
            nn.Linear(2048 + 768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x1 = self.xception(x)
        x2 = self.vit(x)
        return self.fusion(torch.cat([x1, x2], dim=1))


def load_model():
    model = HybridModel(num_classes=3).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    return model

model = load_model()
print(f"Model loaded on {device}")

# ── TRANSFORMS ────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# 5 TTA transforms — slight variations each pass
tta_transforms = [
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((int(IMG_SIZE*1.1), int(IMG_SIZE*1.1))), transforms.CenterCrop(IMG_SIZE), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ColorJitter(brightness=0.1, contrast=0.1), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomRotation(5), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
]

# ── GRAD-CAM ──────────────────────────────────────────────────────────────────
def generate_gradcam(img_tensor):
    gradients, activations = [], []

    def fwd_hook(module, input, output):
        activations.append(output)

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.xception.conv4
    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_backward_hook(bwd_hook)

    out = model(img_tensor.unsqueeze(0).to(device))
    pred = out.argmax(1)
    model.zero_grad()
    out[0, pred].backward()

    fh.remove()
    bh.remove()

    grad = gradients[0].cpu().detach()
    act  = activations[0].cpu().detach()
    weights = grad.mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam.squeeze().numpy(), (IMG_SIZE, IMG_SIZE))
    return cam

# ── PREDICTION ────────────────────────────────────────────────────────────────
def predict(image):
    if image is None:
        return None, None, "Please upload an image.", None

    # preprocess
    img_pil     = Image.fromarray(image).convert('RGB')
    img_resized = img_pil.resize((IMG_SIZE, IMG_SIZE))
    img_np      = np.array(img_resized) / 255.0
    img_tensor  = transform(img_pil)

    # inference with TTA + temperature scaling
    all_logits = []
    with torch.no_grad():
        for tfm in tta_transforms:
            t = tfm(img_pil).unsqueeze(0).to(device)
            all_logits.append(model(t))
    avg_logits = torch.stack(all_logits).mean(dim=0)
    probs      = torch.softmax(avg_logits / TEMPERATURE, dim=1).cpu().numpy()[0]

    pred_idx   = probs.argmax()
    pred_class = CLASSES[pred_idx]
    confidence = probs[pred_idx] * 100

    # grad-cam
    cam     = generate_gradcam(img_tensor)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.45 * img_np + 0.55 * heatmap, 0, 1)
    overlay = (overlay * 255).astype(np.uint8)

    # confidence dict for gr.Label
    conf_dict = {LABELS[cls]: float(probs[i]) for i, cls in enumerate(CLASSES)}

    # result text with confidence level indicator
    if confidence >= 80:
        result = f"**{LABELS[pred_class]}** — {confidence:.1f}% 🟢"
    elif confidence >= 55:
        result = f"**{LABELS[pred_class]}** — {confidence:.1f}% 🟡 Moderate"
    else:
        result = f"**{LABELS[pred_class]}** — {confidence:.1f}% 🔴 Uncertain"

    return overlay, conf_dict, result, pred_class

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #080c14;
    --surface: #0f1624;
    --surface2: #162032;
    --border: #1e2d45;
    --accent: #00d4ff;
    --accent2: #7c3aed;
    --green: #10b981;
    --orange: #f59e0b;
    --red: #ef4444;
    --text: #e2e8f0;
    --muted: #64748b;
}

* { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text) !important;
    min-height: 100vh;
}

.app-header {
    text-align: center;
    padding: 48px 24px 32px;
    position: relative;
    border-bottom: 1px solid var(--border);
    margin-bottom: 32px;
    background: radial-gradient(ellipse at 50% -20%, rgba(0,212,255,0.08) 0%, transparent 60%);
}

.app-header h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    font-size: 42px !important;
    background: linear-gradient(135deg, #ffffff 0%, #00d4ff 50%, #7c3aed 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin-bottom: 12px !important;
    line-height: 1.1 !important;
}

.app-header p {
    color: var(--muted) !important;
    font-size: 15px !important;
    font-weight: 300 !important;
    margin: 0 !important;
}

.badge-row {
    display: flex;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 20px;
}

.badge {
    padding: 4px 14px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    border: 1px solid;
}

.badge-blue   { background: rgba(0,212,255,0.08);  border-color: rgba(0,212,255,0.3);  color: #00d4ff; }
.badge-green  { background: rgba(16,185,129,0.08); border-color: rgba(16,185,129,0.3); color: #10b981; }
.badge-purple { background: rgba(124,58,237,0.08); border-color: rgba(124,58,237,0.3); color: #a78bfa; }
.badge-orange { background: rgba(245,158,11,0.08); border-color: rgba(245,158,11,0.3); color: #f59e0b; }

.panel-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.upload-box {
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    background: var(--surface2) !important;
    transition: all 0.3s !important;
    min-height: 280px !important;
}

.upload-box:hover {
    border-color: var(--accent) !important;
    background: rgba(0,212,255,0.03) !important;
}

.predict-btn {
    width: 100% !important;
    padding: 14px !important;
    background: linear-gradient(135deg, #00d4ff, #7c3aed) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
    letter-spacing: 0.5px !important;
    margin-top: 12px !important;
}

.predict-btn:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(0,212,255,0.25) !important;
}

.result-box {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 20px !important;
    text-align: center !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    min-height: 80px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.label-container {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

.heatmap-box img {
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
}

.stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 24px;
}

.stat-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

.stat-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 24px;
    font-weight: 700;
    color: var(--accent);
}

.stat-label {
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
}

.app-footer {
    text-align: center;
    padding: 32px 24px;
    border-top: 1px solid var(--border);
    margin-top: 48px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 1px;
}

.gr-box, .gr-form, .gr-panel {
    background: var(--surface) !important;
    border-color: var(--border) !important;
}

label, .gr-block-label span {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    color: var(--accent) !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}

.gr-markdown p, .gr-markdown {
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
"""

# ── GRADIO UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="DeepGuard — Deepfake Detection") as demo:

    gr.HTML("""
    <div class="app-header">
        <h1>🛡️ DeepGuard</h1>
        <p>Advanced Deepfake Detection System powered by Hybrid XceptionNet + Vision Transformer</p>
        <div class="badge-row">
            <span class="badge badge-blue">XceptionNet + ViT</span>
            <span class="badge badge-green">99.84% Val Accuracy</span>
            <span class="badge badge-purple">Grad-CAM Explainability</span>
            <span class="badge badge-orange">5× TTA Averaging</span>
            <span class="badge badge-blue">Temperature Scaled</span>
        </div>
    </div>
    """)

    gr.HTML("""
    <div class="stats-row" style="max-width:900px; margin: 0 auto 32px; padding: 0 16px;">
        <div class="stat-card">
            <div class="stat-value">99.84%</div>
            <div class="stat-label">Validation Accuracy</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">210K</div>
            <div class="stat-label">Training Images</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">5×TTA</div>
            <div class="stat-label">Augmented Passes</div>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1):
            gr.HTML('<div class="panel-title">⬆ Upload Image</div>')
            input_image = gr.Image(
                label="",
                type="numpy",
                elem_classes=["upload-box"],
                height=300,
            )
            predict_btn = gr.Button(
                "🔍  Analyze Image",
                elem_classes=["predict-btn"],
                variant="primary"
            )
            gr.HTML("""
            <div style="margin-top:16px; padding:14px; background:#0f1624; border:1px solid #1e2d45; border-radius:10px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#64748b; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px;">Confidence Guide</div>
                <div style="font-size:13px; color:#94a3b8;">
                    🟢 Above 80% → High confidence<br>
                    🟡 55–80% → Moderate<br>
                    🔴 Below 55% → Uncertain
                </div>
            </div>
            """)

        with gr.Column(scale=1):
            gr.HTML('<div class="panel-title">📊 Detection Result</div>')
            result_text = gr.Markdown(
                value="*Upload an image and click Analyze to see results*",
                elem_classes=["result-box"]
            )
            confidence_label = gr.Label(
                label="Confidence Scores",
                num_top_classes=3,
                elem_classes=["label-container"]
            )

    with gr.Row():
        with gr.Column():
            gr.HTML('<div class="panel-title">🔥 Grad-CAM Explainability Heatmap</div>')
            heatmap_output = gr.Image(
                label="",
                type="numpy",
                elem_classes=["heatmap-box"],
                height=300,
                interactive=False
            )
            gr.HTML("""
            <div style="padding:12px 16px; background:#0f1624; border:1px solid #1e2d45; border-radius:10px; margin-top:12px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#00d4ff; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;">How to read the heatmap</div>
                <div style="font-size:13px; color:#94a3b8; line-height:1.7;">
                    🔴 <strong style="color:#ef4444;">Red/Hot regions</strong> → areas the model focused on most<br>
                    🔵 <strong style="color:#60a5fa;">Blue/Cool regions</strong> → less important areas<br>
                    Manipulated regions in deepfakes appear as hotspots
                </div>
            </div>
            """)

    with gr.Accordion("⚙️  How DeepGuard Works", open=False):
        gr.HTML("""
        <div style="padding: 24px; display: grid; grid-template-columns: repeat(3,1fr); gap: 16px;">
            <div style="background:#0f1624; border:1px solid #1e2d45; border-radius:12px; padding:20px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#00d4ff; margin-bottom:12px;">01 · XCEPTIONNET</div>
                <div style="font-size:13px; color:#94a3b8; line-height:1.7;">Detects pixel-level artifacts, compression artifacts, and low-level manipulation traces invisible to the human eye.</div>
            </div>
            <div style="background:#0f1624; border:1px solid #1e2d45; border-radius:12px; padding:20px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#a78bfa; margin-bottom:12px;">02 · VISION TRANSFORMER</div>
                <div style="font-size:13px; color:#94a3b8; line-height:1.7;">Captures global semantic inconsistencies, unnatural lighting, and structural anomalies across the full image context.</div>
            </div>
            <div style="background:#0f1624; border:1px solid #1e2d45; border-radius:12px; padding:20px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#10b981; margin-bottom:12px;">03 · TTA + TEMP SCALING</div>
                <div style="font-size:13px; color:#94a3b8; line-height:1.7;">5 augmented passes averaged with temperature scaling to prevent overconfident predictions.</div>
            </div>
        </div>
        """)

    gr.HTML("""
    <div class="app-footer">
        DeepGuard · Kuldeep Mishra · IIIT Lucknow<br>
        Hybrid XceptionNet + ViT · TTA + Temperature Scaling · 210,590 Training Images
    </div>
    """)

    predict_btn.click(
        fn=predict,
        inputs=[input_image],
        outputs=[heatmap_output, confidence_label, result_text, gr.State()]
    )

    input_image.change(
        fn=lambda x: ("*Image uploaded. Click **Analyze** to detect.*", None, None, None) if x is not None else ("*Upload an image and click Analyze to see results*", None, None, None),
        inputs=[input_image],
        outputs=[result_text, heatmap_output, confidence_label, gr.State()]
    )

# ── LAUNCH ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
    )