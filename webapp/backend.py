import torch
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import io
import base64
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import os
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU()
        )
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
w, h = 448, 448
n_classes = 10

color_palette = np.array([
    [0, 0, 0],        # Background - black
    [34, 139, 34],    # Trees - forest green
    [0, 255, 0],      # Lush Bushes - lime
    [210, 180, 140],  # Dry Grass - tan
    [139, 90, 43],    # Dry Bushes - brown
    [128, 128, 0],    # Ground Clutter - olive
    [139, 69, 19],    # Logs - saddle brown
    [128, 128, 128],  # Rocks - gray
    [160, 82, 45],    # Landscape - sienna
    [135, 206, 235],  # Sky - sky blue
], dtype=np.uint8)

def mask_to_color(mask):
    height, width = mask.shape
    color_mask = np.zeros((height, width, 3), dtype=np.uint8)
    for class_id in range(n_classes):
        color_mask[mask == class_id] = color_palette[class_id]
    return color_mask

transform = transforms.Compose([
    transforms.Resize((h, w)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

backbone_model = None
classifier = None

@app.on_event("startup")
def load_models():
    global backbone_model, classifier
    print("Loading AI Architecture for Server...")
    # Load DINOv2
    backbone_model = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vits14")
    backbone_model.eval()
    backbone_model.to(device)
    
    # Load Head
    classifier = SegmentationHeadConvNeXt(in_channels=384, out_channels=n_classes, tokenW=w//14, tokenH=h//14)
    model_path = r"c:\Users\nanic\Hackathon\scripts\segmentation_head.pth"
    classifier.load_state_dict(torch.load(model_path, map_location=device))
    classifier.eval()
    classifier.to(device)
    print("AI Model loaded and ready!")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    original_size = image.size
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = backbone_model.forward_features(img_tensor)["x_norm_patchtokens"]
        logits = classifier(output)
        outputs = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        pred_mask = torch.argmax(outputs, dim=1)[0].cpu().numpy()
        
    color_mask = mask_to_color(pred_mask)
    # Using Nearest to preserve edges just like we fixed earlier
    result_image = Image.fromarray(color_mask).resize(original_size, Image.NEAREST)
    
    # Calculate composition stats
    unique, counts = np.unique(pred_mask, return_counts=True)
    total_pixels = pred_mask.size
    stats = {}
    for u, c in zip(unique, counts):
        stats[str(int(u))] = float(c) / total_pixels * 100.0
        
    buffered = io.BytesIO()
    result_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return {"mask": img_str, "stats": stats}


@app.get("/")
def serve_html():
    file_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(file_path, "r") as f:
        return HTMLResponse(content=f.read(), status_code=200)
