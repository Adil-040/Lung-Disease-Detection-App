# ============================================================
#  MODEL ENGINE — Optimized Inference + Lung-Masked Grad-CAM
#  Handles: Model loading, CLAHE preprocessing, prediction,
#  lung segmentation, and Grad-CAM heatmap generation.
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import transforms, models
from PIL import Image
import streamlit as st
from functools import lru_cache


# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
CLASSES = ['COVID', 'Normal', 'Pneumonia', 'Pneumothorax', 'Tuberculosis']
IMG_SIZE = 224
DISPLAY_SIZE = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
#  MODEL LOADING — Cached for speed
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(model_path: str = "resnet101_lung_model_320.pth"):
    """Load the ResNet101 model with caching for instant reuse."""
    model = models.resnet101(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, len(CLASSES))
    )
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    return model


# ─────────────────────────────────────────────
#  PREPROCESSING — CLAHE + Transforms
# ─────────────────────────────────────────────
def apply_clahe(image: Image.Image) -> Image.Image:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to enhance chest X-ray contrast for better model performance."""
    img_np = np.array(image.convert("L"))  # Convert to grayscale
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_np)
    # Convert back to 3 channel for model input
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(enhanced_rgb)


def get_transform():
    """Get the standard preprocessing transform pipeline."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


# ─────────────────────────────────────────────
#  LUNG SEGMENTATION — OpenCV-based
# ─────────────────────────────────────────────
def segment_lungs(image: Image.Image) -> np.ndarray:
    """Segment lung regions from a chest X-ray using advanced thresholding
    and contour analysis. Returns a binary mask where lungs = 255, background = 0.
    """
    # Convert to grayscale numpy array
    gray = np.array(image.convert("L"))
    h, w = gray.shape

    # Step 1: Apply strong Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    # Step 2: Apply Otsu's thresholding for robust binarization
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 3: Aggressive morphological operations to isolate lungs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=5)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=3)
    
    # Additional closing to fill small holes in lung area
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=2)

    # Step 4: Find contours — keep only the two largest (left & right lung)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter contours by area — lungs should be significantly large
    min_area = h * w * 0.01  # At least 1% of image area
    lung_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    # Sort by area and keep top 2 (left and right lung)
    lung_contours = sorted(lung_contours, key=cv2.contourArea, reverse=True)[:2]

    # Create the mask
    mask = np.zeros((h, w), dtype=np.uint8)
    if lung_contours:
        # Draw filled contours for lungs
        cv2.drawContours(mask, lung_contours, -1, 255, -1)
        
        # Smooth the mask edges slightly (but keep it tight to chest)
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        
        # Ensure binary (0 or 255)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    else:
        # Fallback: use the thresholded binary directly (usually works well)
        mask = binary

    return mask


# ─────────────────────────────────────────────
#  PREDICTION — Fast inference
# ─────────────────────────────────────────────
def predict(model, image: Image.Image):
    """Run inference on a chest X-ray image.
    Returns: (predicted_class, confidence, all_predictions, output_tensor, input_tensor)
    """
    # Apply CLAHE preprocessing
    enhanced = apply_clahe(image)

    # Transform
    transform = get_transform()
    tensor = transform(enhanced).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(True)

    # Forward pass
    output = model(tensor)
    probs = torch.softmax(output, dim=1)[0]
    idx = torch.argmax(probs).item()
    top_label = CLASSES[idx]
    top_prob = float(probs[idx])

    # Sorted predictions
    predictions = sorted(
        [(CLASSES[i], float(probs[i])) for i in range(len(CLASSES))],
        key=lambda x: x[1],
        reverse=True
    )

    return top_label, top_prob * 100, predictions, output, tensor, idx


# ─────────────────────────────────────────────
#  GRAD-CAM — Simple & Conservative
# ─────────────────────────────────────────────
class GradCAM:
    """Simple Grad-CAM that only highlights actual disease regions."""

    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        """Register hooks on the last conv layer."""
        target_layer = self.model.layer4[-1]

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, image: Image.Image, output_tensor, input_tensor, class_idx: int):
        """Generate simple, non-aggressive Grad-CAM overlay."""
        
        # Backward pass
        self.model.zero_grad()
        output_tensor[0, class_idx].backward(retain_graph=True)

        # Compute weights
        weights = torch.mean(self.gradients, dim=[0, 2, 3])
        cam = torch.zeros(self.activations.shape[2:], device=DEVICE)
        for i, w in enumerate(weights):
            cam += w * self.activations[0, i, :, :]

        # ReLU and normalize
        cam = torch.nn.functional.relu(cam)
        cam = cam.cpu().numpy()
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize
        cam_resized = cv2.resize(cam, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_LINEAR)

        # Get lung mask
        lung_mask = segment_lungs(image)
        lung_mask_resized = cv2.resize(lung_mask, (DISPLAY_SIZE, DISPLAY_SIZE))
        lung_mask_norm = lung_mask_resized.astype(np.float32) / 255.0

        # Apply lung mask
        cam_masked = cam_resized * lung_mask_norm
        if cam_masked.max() > 0:
            cam_masked = cam_masked / cam_masked.max()

        # VERY STRICT THRESHOLDING — Only show strong activations
        # For normal: show almost nothing
        # For disease: show only real pathology regions
        threshold_value = 0.50  # Only top 50% of activations
        threshold_mask = cam_masked > threshold_value
        
        # Count how many pixels are activated
        activated_pixels = threshold_mask.sum()
        total_lung_pixels = (lung_mask_norm > 0.5).sum()
        activation_ratio = activated_pixels / max(total_lung_pixels, 1)
        
        # If less than 5% of lung area is activated, this is likely NORMAL
        # Show minimal heatmap
        if activation_ratio < 0.05:
            threshold_value = 0.75  # Very high threshold for normal cases
            threshold_mask = cam_masked > threshold_value

        # Create colored heatmap
        heatmap_uint8 = np.uint8(255 * cam_masked)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        heatmap_colored[~threshold_mask] = 0

        # Prepare original image
        display_img = np.array(image.resize((DISPLAY_SIZE, DISPLAY_SIZE)))
        if len(display_img.shape) == 2:
            display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2RGB)

        # Overlay — only where threshold is high
        alpha = 0.55
        overlay = display_img.copy().astype(np.float32)
        if threshold_mask.any():
            overlay[threshold_mask] = cv2.addWeighted(
                display_img[threshold_mask].astype(np.float32), 1 - alpha,
                heatmap_colored[threshold_mask].astype(np.float32), alpha, 0
            )
        overlay = np.uint8(np.clip(overlay, 0, 255))

        # Create comparison image
        comparison = self._create_comparison(display_img, heatmap_colored, overlay)

        return overlay, heatmap_colored, comparison

    def _create_comparison(self, original, heatmap, overlay):
        """Create side-by-side comparison."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        color = (255, 255, 255)
        
        orig = original.copy()
        heat = heatmap.copy()
        over = overlay.copy()
        
        cv2.putText(orig, "Original", (10, 25), font, font_scale, color, thickness)
        cv2.putText(heat, "Heatmap", (10, 25), font, font_scale, color, thickness)
        cv2.putText(over, "Overlay", (10, 25), font, font_scale, color, thickness)
        
        return np.hstack([orig, heat, over])


# ─────────────────────────────────────────────
#  CONVENIENCE: Full prediction pipeline
# ─────────────────────────────────────────────
def full_prediction_pipeline(model, gradcam: GradCAM, image: Image.Image):
    """Run the complete prediction + Grad-CAM pipeline.

    Returns a dict with all results needed for display and reporting.
    """
    # Run prediction
    pred_class, confidence, all_predictions, output, tensor, idx = predict(model, image)

    # Generate Grad-CAM
    overlay, heatmap_colored, comparison = gradcam.generate(image, output, tensor, idx)

    # Display image
    display_image = np.array(image.resize((DISPLAY_SIZE, DISPLAY_SIZE)))
    if len(display_image.shape) == 2:
        display_image = cv2.cvtColor(display_image, cv2.COLOR_GRAY2RGB)

    return {
        "pred_class": pred_class,
        "confidence": confidence,
        "all_predictions": all_predictions,
        "display_image": display_image,
        "gradcam_overlay": overlay,
        "heatmap_colored": heatmap_colored,
        "comparison": comparison,
    }
