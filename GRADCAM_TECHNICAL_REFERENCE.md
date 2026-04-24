# 🔬 Grad-CAM Technical Reference Guide
## Advanced Implementation Details & Code Examples

---

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Class Hierarchy](#class-hierarchy)
3. [Method Reference](#method-reference)
4. [Code Examples](#code-examples)
5. [Troubleshooting](#troubleshooting)
6. [Performance Tips](#performance-tips)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    ResNet-101 Model                         │
│  (Input) → Conv₁ → Block₁ → Block₂ → Block₃ → Block₄      │
│                                              └─→ Grad-CAM    │
└─────────────────────────────────────────────────────────────┘
                             ↓
                   Capture Activations (A)
                   Capture Gradients (∇)
                             ↓
              Compute Weights w = GAP(∇)
                             ↓
           Combine: CAM = Σ wᵢ × Aᵢ
                             ↓
              Apply ReLU: CAM = max(0, CAM)
                             ↓
           Normalize: CAM ∈ [0, 1]
                             ↓
              Resize to Image Size
                             ↓
         Apply Lung Mask (Exclude Non-Lung)
                             ↓
           Morphological Noise Removal
                             ↓
         Sharpen (CLAHE + Unsharp Mask)
                             ↓
        Adaptive Thresholding (Percentile)
                             ↓
       Colormap (HOT) + Overlay
```

---

## Class Hierarchy

```python
class GradCAM:
    ├── __init__(model, verbose=False)
    │
    ├── _find_target_layer()          # Requirement 1
    ├── _register_hooks()
    │
    ├── _normalize_min_max()           # Requirement 2
    ├── _remove_noise()                # Requirement 5
    ├── _adaptive_threshold()          # Requirement 6
    ├── _apply_lung_mask()             # Requirement 8
    ├── _sharpen_heatmap()             # Requirement 9
    │
    ├── generate()                     # Main pipeline
    │   ├── ReLU activation            # Requirement 3
    │   ├── Bilinear resize            # Requirement 4
    │   ├── Lung masking               # Requirement 8
    │   ├── Sharpening                 # Requirement 9
    │   └── Overlay creation           # Requirement 7
    │
    ├── _create_comparison_image()     # Requirement 10
    └── _save_comparison()             # Requirement 10
```

---

## Method Reference

### 1. `__init__(model, verbose=False)`
**Purpose**: Initialize Grad-CAM with a PyTorch model

**Parameters**:
- `model` (nn.Module): Trained neural network
- `verbose` (bool): Print debug information

**Example**:
```python
model = load_model()
gradcam = GradCAM(model, verbose=True)
```

---

### 2. `_find_target_layer()`
**Purpose**: Automatically detect the last convolutional layer

**Returns**: Reference to the target conv layer

**How it works**:
```python
def _find_target_layer(self):
    last_conv_layer = None
    for name, module in self.model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv_layer = module
            last_conv_name = name  # e.g., "layer4.2.conv3"
    
    if hasattr(self.model, 'layer4'):  # ResNet-specific
        return self.model.layer4[-1]
    return last_conv_layer
```

**Compatible Architectures**:
- ✓ ResNet (layer4[-1].conv3)
- ✓ VGG (features[-2])
- ✓ DenseNet (features[-1])
- ✓ EfficientNet (conv_head)
- ✓ Any custom CNN with Conv2d layers

---

### 3. `_normalize_min_max(x)`
**Purpose**: Min-max normalization to [0, 1]

**Formula**:
```
x_normalized = (x - min(x)) / (max(x) - min(x))
```

**Code**:
```python
def _normalize_min_max(self, x):
    x_min, x_max = x.min(), x.max()
    if x_max - x_min > 1e-5:  # Avoid division by zero
        return (x - x_min) / (x_max - x_min)
    return x  # Return as-is if range is too small
```

**Why**:
- Consistent scale across operations
- Prevents saturation
- Required before colormap application

---

### 4. `_remove_noise(cam)`
**Purpose**: Clean up salt-and-pepper noise using morphological operations

**Operations**:
```python
def _remove_noise(self, cam: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # Remove small noise blobs
    cam_clean = cv2.morphologyEx(cam, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Fill small holes in disease regions
    cam_clean = cv2.morphologyEx(cam_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    return cam_clean
```

**Kernel Shapes**:
```
Ellipse:      Rect:         Cross:
  . .          ###           . #
 .....         ###          ####
  . .          ###           . #
```

**Erosion vs Dilation**:
- **Erosion**: Shrinks white regions, removes small objects
- **Dilation**: Grows white regions, fills holes
- **Opening** (Erode→Dilate): Remove noise while preserving shape
- **Closing** (Dilate→Erode): Fill holes while preserving shape

---

### 5. `_adaptive_threshold(cam, percentile=65)`
**Purpose**: Select only the strongest activations

**Formula**:
```python
def _adaptive_threshold(self, cam: np.ndarray, percentile: int = 65) -> np.ndarray:
    threshold = np.percentile(cam[cam > 0], percentile)
    binary_mask = (cam >= threshold).astype(np.uint8)
    return binary_mask
```

**Percentile Guidance**:
| Percentile | Regions Shown | Use Case |
|-----------|---------------|----------|
| 50% | All activations > median | Experimental |
| 60% | Strong activations | General-purpose |
| 65% | Very strong activations | **Default (best)** |
| 70% | Strongest only | Conservative (few regions) |
| 80% | Extreme only | High confidence only |

---

### 6. `_apply_lung_mask(cam, lung_mask)`
**Purpose**: Restrict heatmap to lung parenchyma only

**Steps**:
1. **Segment lungs** using Otsu + morphological ops
2. **Erode mask** to remove pleural edges and borders
3. **Multiply** Grad-CAM by binary mask
4. **Re-normalize** after masking

**Code**:
```python
def _apply_lung_mask(self, cam: np.ndarray, lung_mask: np.ndarray) -> np.ndarray:
    lung_mask_norm = lung_mask.astype(np.float32) / 255.0
    
    # Erode lung mask to exclude pleural borders
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lung_mask_eroded = cv2.erode(lung_mask, kernel, iterations=2)
    lung_mask_norm = lung_mask_eroded.astype(np.float32) / 255.0
    
    cam_masked = cam * lung_mask_norm
    return self._normalize_min_max(cam_masked)
```

**What Gets Masked**:
```
BEFORE:                          AFTER:
┌────────────────────┐          ┌────────────────────┐
│ X  ████████████  X │          │    ████████████    │
│    ██████████████  │          │    ████████████    │
│ ██  ████████████   │          │    ████████████    │
│ X  ███████████X  X │          │    ███████████     │
│ ██  ██████████  ██ │          │    ██████████      │
└────────────────────┘          └────────────────────┘
X = Borders removed              Lung-only heatmap
```

---

### 7. `_sharpen_heatmap(cam)`
**Purpose**: Enhance edge sharpness and contrast

**Two-stage process**:

**Stage 1: CLAHE (Contrast Limited Adaptive Histogram Equalization)**
```python
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
cam_enhanced = clahe.apply(cam_uint8).astype(np.float32) / 255.0
```

**How CLAHE works**:
```
1. Divide image into 4×4 tiles
2. For each tile, compute histogram
3. Clip high values to limit threshold
4. Interpolate between tiles

Result: Enhanced local contrast without over-saturation
```

**Parameters**:
- `clipLimit=3.0`: Maximum value after equalization (prevent over-contrast)
- `tileGridSize=(4, 4)`: Number of grid tiles (4×4 = 16 regions)

**Stage 2: Unsharp Masking**
```python
blurred = cv2.GaussianBlur(cam_enhanced, (5, 5), 1.0)
cam_sharp = cv2.addWeighted(cam_enhanced, 1.5, blurred, -0.5, 0)
```

**Unsharp Formula**:
```
Sharpened = Original×1.5 + (-Blurred)×0.5
          = Original×1.5 - Blurred×0.5
          = Original + (Original - Blurred)×0.5
```

**Visual Effect**:
```
BEFORE SHARPENING:              AFTER SHARPENING:
  Smooth gradient                Sharp boundaries
  ░░░░░░░░░░                     ████████████
  ░░░░░░░░░░                     ░░░░░░░░░░░░
  ░░░░░░░░░░   →                 Edge clearly defined
  Edge blurred
```

---

### 8. `generate(image, output_tensor, input_tensor, class_idx, ...)`
**Purpose**: Main pipeline - generate Grad-CAM visualization

**Parameters**:
```python
image: Image.Image          # Original PIL image
output_tensor: torch.Tensor # Model output logits (shape: [1, num_classes])
input_tensor: torch.Tensor  # Preprocessed input (shape: [1, 3, 224, 224])
class_idx: int              # Predicted class index (0-4)
save_comparison: bool       # Save side-by-side image
output_dir: str             # Where to save comparison
```

**Returns**:
```python
overlay: np.ndarray         # Blended heatmap on original (RGB, 512×512)
heatmap_colored: np.ndarray # Pure colored heatmap (RGB, 512×512)
comparison: np.ndarray      # [Original | Heatmap | Overlay] (RGB, 512×1536)
```

**Execution Pipeline**:
```python
def generate(self, image, output_tensor, input_tensor, class_idx, ...):
    # Step 1: Backward pass to capture gradients
    self.model.zero_grad()
    output_tensor[0, class_idx].backward(retain_graph=True)
    
    # Step 2: Compute Grad-CAM weights (Req 2)
    weights = torch.mean(self.gradients, dim=[0, 2, 3])  # GAP
    
    # Step 3: Weighted sum of activation maps (Req 3)
    cam = torch.zeros(self.activations.shape[2:], device=DEVICE)
    for i, w in enumerate(weights):
        cam += w * self.activations[0, i, :, :]
    
    # Step 4: ReLU and normalize (Req 3, Req 2)
    cam = torch.nn.functional.relu(cam)
    cam = cam.cpu().numpy()
    cam = self._normalize_min_max(cam)
    
    # Step 5: Resize (Req 4)
    cam_resized = cv2.resize(cam, (512, 512), interpolation=cv2.INTER_LINEAR)
    
    # Step 6: Noise removal (Req 5)
    cam_clean = self._remove_noise(cam_resized)
    
    # Step 7: Lung masking (Req 8)
    lung_mask = segment_lungs(image)
    lung_mask_resized = cv2.resize(lung_mask, (512, 512))
    cam_masked = self._apply_lung_mask(cam_clean, lung_mask_resized)
    
    # Step 8: Sharpening (Req 9)
    cam_sharp = self._sharpen_heatmap(cam_masked)
    
    # Step 9: Thresholding (Req 6)
    threshold_value = np.percentile(cam_sharp[cam_sharp > 0], 65)
    threshold_mask = cam_sharp >= threshold_value
    
    # Step 10: Colormap and overlay (Req 7, 10)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_sharp), cv2.COLORMAP_HOT)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_colored[~threshold_mask] = [0, 0, 0]
    
    overlay = blend_images(image, heatmap_colored, threshold_mask, alpha=0.4)
    comparison = self._create_comparison_image(image, heatmap_colored, overlay)
    
    return overlay, heatmap_colored, comparison
```

---

## Code Examples

### Example 1: Basic Usage
```python
import torch
from PIL import Image
from src.model_engine import load_model, GradCAM, full_prediction_pipeline

# Load model and Grad-CAM
model = load_model("resnet101_lung_model_320.pth")
gradcam = GradCAM(model, verbose=True)

# Load image
image = Image.open("patient_xray.jpg").convert("RGB")

# Run full pipeline
results = full_prediction_pipeline(model, gradcam, image)

print(f"Predicted: {results['pred_class']}")
print(f"Confidence: {results['confidence']:.2f}%")

# Display results
import cv2
cv2.imshow("Comparison", cv2.cvtColor(results['comparison'], cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
```

---

### Example 2: Save Grad-CAM with Files
```python
import numpy as np
import cv2
from PIL import Image

# Generate Grad-CAM
overlay, heatmap, comparison = gradcam.generate(
    image=image,
    output_tensor=output,
    input_tensor=tensor,
    class_idx=class_index,
    save_comparison=True,
    output_dir="./results"
)

# Save individually
cv2.imwrite("original.png", cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
cv2.imwrite("heatmap.png", cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
cv2.imwrite("overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
cv2.imwrite("comparison.png", cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
```

---

### Example 3: Different Colormaps
```python
import cv2

heatmap_uint8 = np.uint8(255 * cam_masked)

# Try different colormaps
colormaps = {
    'HOT': cv2.COLORMAP_HOT,          # Red/Yellow (best for medical)
    'JET': cv2.COLORMAP_JET,          # Blue/Red (traditional)
    'VIRIDIS': cv2.COLORMAP_VIRIDIS,  # Purple/Yellow (scientific)
    'INFERNO': cv2.COLORMAP_INFERNO,  # Black/Yellow (dark-friendly)
}

for name, colormap in colormaps.items():
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    cv2.imwrite(f"heatmap_{name}.png", heatmap_colored)
```

---

### Example 4: Custom Thresholding
```python
# Different percentile thresholds for different use cases
percentiles = [50, 60, 65, 70, 80]

for p in percentiles:
    # Compute threshold
    threshold = np.percentile(cam_sharp[cam_sharp > 0], p)
    binary_mask = (cam_sharp >= threshold).astype(np.uint8)
    
    # Create visualization
    result = original_image.copy()
    result[binary_mask > 0] = overlay[binary_mask > 0]
    
    cv2.imwrite(f"overlay_p{p}.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f"Percentile {p}: {(binary_mask > 0).sum()} pixels highlighted")
```

---

### Example 5: Batch Processing
```python
import os
from pathlib import Path

# Process multiple images
image_dir = "./patient_xrays"
output_dir = "./grad_cam_results"
os.makedirs(output_dir, exist_ok=True)

for image_file in Path(image_dir).glob("*.jpg"):
    # Load image
    image = Image.open(image_file).convert("RGB")
    
    # Run pipeline
    results = full_prediction_pipeline(model, gradcam, image)
    
    # Save comparison
    output_path = Path(output_dir) / f"{image_file.stem}_comparison.png"
    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(results['comparison'], cv2.COLOR_RGB2BGR)
    )
    
    print(f"✓ {image_file.name}: {results['pred_class']} ({results['confidence']:.1f}%)")
```

---

## Troubleshooting

### Issue: Heatmap is all black
**Causes**:
- Model not properly loaded
- Gradients not captured correctly
- Wrong class index

**Solution**:
```python
# Add debugging
gradcam = GradCAM(model, verbose=True)
print("Activations shape:", gradcam.activations.shape)
print("Gradients shape:", gradcam.gradients.shape)
```

---

### Issue: Heatmap is uniform (no patterns)
**Causes**:
- Model underfitted or randomlyweighting
- Backward pass not working

**Solution**:
```python
# Check gradients exist
assert gradcam.gradients is not None, "Gradients not captured"
print("Gradient min/max:", gradcam.gradients.min(), gradcam.gradients.max())

# Verify model is in eval mode
model.eval()
```

---

### Issue: Heatmap highlights entire image
**Causes**:
- Lung mask not working
- Thresholding too permissive

**Solution**:
```python
# Test lung segmentation
from src.model_engine import segment_lungs

mask = segment_lungs(image)
cv2.imshow("Lung Mask", mask)
# Check if mask correctly isolates lungs

# Increase threshold
threshold = np.percentile(cam[cam > 0], 75)  # Use 75% instead of 65%
```

---

### Issue: Heatmap too noisy
**Causes**:
- Noise removal not aggressive enough
- Threshold too permissive

**Solution**:
```python
# More aggressive morphological operations
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # Larger kernel
cam_clean = cv2.morphologyEx(cam, cv2.MORPH_OPEN, kernel, iterations=2)
```

---

## Performance Tips

### 1. **Caching**
```python
@st.cache_resource  # For Streamlit apps
def init_gradcam():
    model = load_model()
    return GradCAM(model)
```

### 2. **Batch Processing**
```python
# Process multiple images efficiently
batch_images = [Image.open(f) for f in image_files]
for img in batch_images:
    results = full_prediction_pipeline(model, gradcam, img)
```

### 3. **GPU Acceleration**
```python
import torch

# Ensure GPU is used
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(DEVICE)
tensor = tensor.to(DEVICE)

# Check GPU memory
print(torch.cuda.memory_allocated() / 1e9, "GB")
```

### 4. **Memory Management**
```python
# Clear intermediate tensors
with torch.no_grad():
    output = model(tensor)  # Don't track gradients for this

# Detach when not needed
activations = output.detach()
```

---

**Last Updated**: April 24, 2026  
**Version**: 2.0  
**Status**: ✅ Production-Ready
