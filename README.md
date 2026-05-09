# 🛡️ DeepGuard — Deepfake Detection System

A deepfake detection tool I built during my time at IIIT Lucknow. It classifies images into three categories — **Real**, **AI Generated**, and **Deepfake** — using a hybrid model that combines XceptionNet and Vision Transformer.

The whole idea came from wanting something that doesn't just slap a label on an image but actually shows *where* it thinks manipulation happened. That's why I added Grad-CAM heatmaps — you can visually see which regions the model is paying attention to.

---

## What it does

Upload any face image and it tells you:
- Whether it's a real photo, an AI-generated image, or a deepfake
- How confident it is (with a traffic-light indicator)
- A heatmap overlay showing which parts of the image triggered the detection

---

## Model Architecture

I went with a hybrid approach instead of a single backbone because neither XceptionNet nor ViT alone was catching everything:

**XceptionNet** — really good at finding low-level pixel artifacts, JPEG compression traces, and the kind of blurring that happens around face edges in deepfakes.

**Vision Transformer (ViT-Base/16)** — better at understanding the full image context. Picks up on things like unnatural lighting, eye reflections that don't match, or structural weirdness that CNNs miss because they look locally.

The features from both are concatenated and passed through a fusion head:

```
XceptionNet (2048-d) ──┐
                        ├──► Linear(2816→512) → BN → ReLU → Dropout
ViT-Base (768-d)    ──┘         → Linear(512→256) → BN → ReLU → Dropout
                                    → Linear(256→3)
```

---

## Training Details

| | |
|---|---|
| Dataset | 210,590 images (balanced, ~70K per class) |
| Split | 70% train / 15% val / 15% test |
| GPU | NVIDIA RTX 3050 6GB |
| Val Accuracy | 99.84% |
| Test Accuracy | ~100% |

Training was done in two phases — first with frozen backbones to warm up the fusion head, then full fine-tuning end-to-end.

Data augmentation during training: horizontal flip, random rotation (±10°), color jitter (brightness/contrast/saturation).

---

## Inference Pipeline

At prediction time, the model doesn't just run once. It uses **5× Test-Time Augmentation (TTA)** — the same image is passed through 5 different transforms and the logits are averaged. This makes it much less sensitive to image orientation, compression, or slight color variations.

On top of that, I apply **temperature scaling** (T=2.5) to the final softmax. Without this, the model was outputting 99.9% confidence on almost everything, which isn't useful. Temperature scaling softens the distribution so the confidence score actually means something.

---

## Confidence Levels

| Indicator | Range | Meaning |
|---|---|---|
| 🟢 | ≥ 80% | High confidence, trust the result |
| 🟡 | 55–80% | Moderate, worth a second look |
| 🔴 | < 55% | Uncertain — could go either way |

---

## Running Locally

```bash
# Clone and navigate
git clone https://github.com/YourUsername/hybrid-deepfake-detection.git
cd hybrid-deepfake-detection

# Set up environment
python -m venv venv
.\venv\Scripts\activate        # Windows
# source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.

> **Note:** You need the trained model weights at `saved_model/final_model.pth`. These aren't included in the repo due to file size — download them separately.

---

## Project Structure

```
hybrid-deepfake-detection/
├── app.py                  # Gradio UI + inference logic
├── notebook.ipynb          # Training notebook
├── saved_model/
│   ├── final_model.pth     # Trained weights (not in repo)
│   └── model_config.json
├── checkpoints/            # Intermediate checkpoints (not in repo)
├── requirements.txt
└── .gitignore
```

---

## Known Limitations

- Works best on face images. Doesn't handle full-body scenes well.
- Compression-heavy images (heavily JPEG'd) sometimes confuse the model because the artifacts overlap with deepfake artifacts.
- The Grad-CAM is attached to XceptionNet's `conv4` layer — it shows CNN attention but not ViT's attention.
- Trained on a specific dataset, so images from generators it hasn't seen (newer models, different pipelines) might fool it.

---

## Dependencies

Main ones: `torch`, `torchvision`, `timm`, `gradio`, `opencv-python`, `Pillow`, `numpy`

Full list in `requirements.txt`.

---

*Built by Kuldeep Mishra — IIIT Lucknow*
