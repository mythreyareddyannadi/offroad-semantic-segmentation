# Off-Road AI Terrain Segmentation

This project is a State-of-the-Art Semantic Segmentation Engine designed for off-road environments. It uses advanced deep learning to classify terrain pixel-by-pixel, identifying environments like *Sky, Landscape, Trees, Dry Grass, and Rocks*.

## 🚀 Key Features and Highlights

- **The Backbone (Meta DINOv2):** Uses the `dinov2_vits14` vision transformer to process deep visual features.
- **Custom Segmentation Head:** A custom-built `ConvNeXt`-style brain that decodes DINOv2 signals into precise 10-class off-road predictions.
- **FastAPI Backend & Web Dashboard:** A complete full-stack web application featuring a "Glassmorphism" UI for drag-and-drop inference and real-time terrain composition breakdowns.
- **Advanced Optimizer:** Trained with `AdamW` and Cosine Annealing Learning Rates instead of standard SGD for rapid, highly stable convergence.
- **Micro-Terrain Macro-Averaging:** Features dynamic class-merging to prevent rare micro-features (like Ground Clutter and Logs) from negatively skewing evaluation metrics.
- **Frequency Weighted IoU (FWIoU):** Completely circumvents the "Class Imbalance Problem" by mathematically scaling the metric scores based on how frequently each terrain actually appears on screen.

## 📊 Class Mapping and Colors

The model segments the off-road scenes into the following 10 classes:

| Class ID | Class Name | Visualization Color |
| :---: | :--- | :--- |
| 0 | Background | Black |
| 1 | Trees | Forest Green |
| 2 | Lush Bushes | Lime |
| 3 | Dry Grass | Tan |
| 4 | Dry Bushes | Brown |
| 5 | Ground Clutter | Olive |
| 6 | Logs | Saddle Brown |
| 7 | Rocks | Gray |
| 8 | Landscape | Sienna |
| 9 | Sky | Sky Blue |

*(Note: During validation and testing, micro-terrains like Lush Bushes and Logs are mathematically fused into their macro-parents like Trees and Landscape to provide accurate FWIoU capabilities.)*

## 📁 Directory Structure

```text
Hackathon/
├── Offroad_Segmentation_Training_Dataset/  # Training and Validation Sets
├── Offroad_Segmentation_testImages/        # Test/Inference Dataset
├── scripts/
│   ├── train_segmentation.py               # Main training script (AdamW, FWIoU)
│   ├── test_segmentation.py                # Evaluation script yielding .txt reports
│   └── segmentation_head.pth               # Pre-trained weights
├── webapp/
│   ├── backend.py                          # FastAPI Inference Server
│   └── index.html                          # Modern Glassmorphism Dashboard
└── README.md
```

## 🛠️ Usage

### 1. The Web Dashboard (Recommended for Demos)
To run the live web application on your local machine:
```bash
cd webapp
python -m uvicorn backend:app --host 0.0.0.0 --port 8000
```
Open **http://127.0.0.1:8000** in your browser to access the drag-and-drop AI dashboard!

### 2. Training the Model
To train the segmentation head from scratch in rapid epochs:
```bash
cd scripts
python train_segmentation.py
```
This automatically outputs training plots, models, and real-time FWIoU logs.

### 3. Evaluating & Testing
To evaluate the trained model on your test set:
```bash
cd scripts
python test_segmentation.py
```
Outputs validation files into `predictions/` and saves `evaluation_metrics.txt` containing the official F1 (Dice) and FWIoU metrics!

## 🧪 Requirements
- Python 3.x
- PyTorch & Torchvision
- FastAPI & Uvicorn
- OpenCV (`cv2`), Pillow (`PIL`), Numpy, Matplotlib, Tqdm
