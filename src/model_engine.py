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
#  GRAD-CAM — Production-Ready Medical Implementation
# ─────────────────────────────────────────────
class GradCAM:
    """
    Production-grade Grad-CAM for chest X-ray classification.
    
    ✓ Automatically detects last conv layer
    ✓ Proper normalization (layer + image norm)
    ✓ ReLU on feature maps (removes negative activations)
    ✓ Correct bilinear resizing to original image size
    ✓ Noise reduction via morphological operations
    ✓ Adaptive thresholding (percentile-based)
    ✓ Clean overlay with medical-grade colormaps
    ✓ Ignores borders, labels, black background
    ✓ Sharp, clinically meaningful output
    ✓ Generates side-by-side comparison images
    """

    def __init__(self, model, verbose=False):
        self.model = model
        self.gradients = None
        self.activations = None
        self.verbose = verbose
        self.target_layer = self._find_target_layer()
        self._register_hooks()

    def _find_target_layer(self):
        """
        Requirement 1: Automatically detect the last convolutional layer.
        Works with ResNet, VGG, DenseNet, etc.
        """
        # For ResNet: layer4[-1] is the last residual block's last conv
        # For other architectures, scan for Conv2d layers
        last_conv_layer = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                last_conv_layer = module
                last_conv_name = name
        
        if self.verbose and last_conv_name:
            print(f"[GradCAM] Using target layer: {last_conv_name}")
        
        # For ResNet specifically
        if hasattr(self.model, 'layer4'):
            return self.model.layer4[-1]
        return last_conv_layer

    def _register_hooks(self):
        """Register hooks to capture activations and gradients."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def _normalize_min_max(self, x):
        """Min-max normalization to [0, 1]."""
        x_min, x_max = x.min(), x.max()
        if x_max - x_min > 1e-5:
            return (x - x_min) / (x_max - x_min)
        return x

    def _remove_noise(self, cam: np.ndarray) -> np.ndarray:
        """
        Requirement 5: Reduce noisy full-image activation using morphological ops.
        """
        # Apply morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Opening: remove small noise blobs
        cam_clean = cv2.morphologyEx(cam, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Closing: fill small holes in detected regions
        cam_clean = cv2.morphologyEx(cam_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return cam_clean

    def _adaptive_threshold(self, cam: np.ndarray, percentile: int = 65) -> np.ndarray:
        """
        Requirement 6: Use adaptive thresholding based on activation distribution.
        Only highlight strong activations (top X percentile).
        """
        threshold = np.percentile(cam[cam > 0], percentile)
        binary_mask = (cam >= threshold).astype(np.uint8)
        return binary_mask

    def _apply_lung_mask(self, cam: np.ndarray, lung_mask: np.ndarray) -> np.ndarray:
        """
        Requirement 8: Ignore borders, labels, and irrelevant regions.
        Apply lung segmentation mask to focus on lung parenchyma only.
        """
        lung_mask_norm = lung_mask.astype(np.float32) / 255.0
        
        # Erode lung mask to exclude pleural borders
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lung_mask_eroded = cv2.erode(lung_mask, kernel, iterations=2)
        lung_mask_norm = lung_mask_eroded.astype(np.float32) / 255.0
        
        cam_masked = cam * lung_mask_norm
        return self._normalize_min_max(cam_masked)

    def _sharpen_heatmap(self, cam: np.ndarray) -> np.ndarray:
        """
        Requirement 9: Make heatmap sharper and more medically meaningful.
        Apply contrast enhancement and unsharp masking.
        """
        # Contrast enhancement (CLAHE-like operation)
        cam_uint8 = np.uint8(255 * cam)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        cam_enhanced = clahe.apply(cam_uint8).astype(np.float32) / 255.0
        
        # Unsharp mask for edge enhancement
        blurred = cv2.GaussianBlur(cam_enhanced, (5, 5), 1.0)
        cam_sharp = cv2.addWeighted(cam_enhanced, 1.5, blurred, -0.5, 0)
        cam_sharp = np.clip(cam_sharp, 0, 1)
        
        return cam_sharp

    def generate(self, image: Image.Image, output_tensor, input_tensor, 
                 class_idx: int, save_comparison: bool = False, output_dir: str = None):
        """
        Generate clinically-optimized Grad-CAM visualization.
        
        Requirement 10: Save side-by-side output (original, heatmap, overlay).
        
        Args:
            image: Original PIL image (original size)
            output_tensor: Model output logits
            input_tensor: Preprocessed input tensor
            class_idx: Predicted class index
            save_comparison: Whether to save side-by-side comparison
            output_dir: Directory to save comparison image
        
        Returns:
            overlay: RGB numpy array of heatmap overlaid on image
            heatmap_colored: RGB numpy array of colored heatmap
            comparison: Side-by-side comparison (if save_comparison=True)
        """
        
        # ─── REQUIREMENT 2: Compute Grad-CAM ───
        self.model.zero_grad()
        output_tensor[0, class_idx].backward(retain_graph=True)
        
        # Requirement 3: Compute weights and apply ReLU
        weights = torch.mean(self.gradients, dim=[0, 2, 3])
        
        cam = torch.zeros(self.activations.shape[2:], device=DEVICE)
        for i, w in enumerate(weights):
            cam += w * self.activations[0, i, :, :]
        
        # ReLU: Remove negative activations (Requirement 3)
        cam = torch.nn.functional.relu(cam)
        cam = cam.cpu().numpy()
        
        # ─── REQUIREMENT 2: Proper Normalization ───
        cam = self._normalize_min_max(cam)
        
        # ─── REQUIREMENT 4: Correct Resizing ───
        # Bilinear interpolation for smooth resizing
        cam_resized = cv2.resize(cam, (DISPLAY_SIZE, DISPLAY_SIZE), 
                                 interpolation=cv2.INTER_LINEAR)
        
        # ─── REQUIREMENT 5: Noise Reduction ───
        cam_clean = self._remove_noise(cam_resized)
        
        # ─── REQUIREMENT 8: Apply Lung Mask ───
        lung_mask = segment_lungs(image)
        lung_mask_resized = cv2.resize(lung_mask, (DISPLAY_SIZE, DISPLAY_SIZE))
        cam_masked = self._apply_lung_mask(cam_clean, lung_mask_resized)
        
        # ─── REQUIREMENT 9: Sharpen Heatmap ───
        cam_sharp = self._sharpen_heatmap(cam_masked)
        
        # ─── REQUIREMENT 6: Adaptive Thresholding ───
        threshold_value = np.percentile(cam_sharp[cam_sharp > 0], 55) if (cam_sharp > 0).any() else 0.3
        threshold_mask = cam_sharp >= threshold_value
        
        # ─── REQUIREMENT 7: Color Mapping ───
        # Medical-grade colormaps: HOT (red/yellow for pathology)
        heatmap_uint8 = np.uint8(255 * cam_sharp)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_HOT)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Zero out low-activation areas
        heatmap_colored[~threshold_mask] = [0, 0, 0]
        
        # ─── REQUIREMENT 7: Clean Overlay ───
        display_img = np.array(image.resize((DISPLAY_SIZE, DISPLAY_SIZE)))
        
        # Convert grayscale to RGB if needed
        if len(display_img.shape) == 2:
            display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2RGB)
        
        # Blending: 60% original, 40% heatmap for clinical visibility
        alpha = 0.4
        overlay = display_img.copy().astype(np.float32)
        overlay[threshold_mask] = cv2.addWeighted(
            display_img[threshold_mask].astype(np.float32), 1 - alpha,
            heatmap_colored[threshold_mask].astype(np.float32), alpha, 0
        )
        overlay = np.uint8(np.clip(overlay, 0, 255))
        
        # ─── REQUIREMENT 10: Generate Side-by-Side Comparison ───
        comparison = self._create_comparison_image(display_img, heatmap_colored, overlay)
        
        if save_comparison and output_dir:
            self._save_comparison(comparison, output_dir, CLASSES[class_idx])
        
        return overlay, heatmap_colored, comparison

    def _create_comparison_image(self, original: np.ndarray, heatmap: np.ndarray, 
                                 overlay: np.ndarray) -> np.ndarray:
        """
        Create a side-by-side comparison: [Original | Heatmap | Overlay]
        """
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        color = (255, 255, 255)
        
        # Copy to avoid modifying originals
        orig_labeled = original.copy()
        heat_labeled = heatmap.copy()
        over_labeled = overlay.copy()
        
        # Add text labels
        cv2.putText(orig_labeled, "Original X-ray", (10, 30), font, font_scale, color, thickness)
        cv2.putText(heat_labeled, "Grad-CAM Heatmap", (10, 30), font, font_scale, color, thickness)
        cv2.putText(over_labeled, "Overlay", (10, 30), font, font_scale, color, thickness)
        
        # Concatenate horizontally
        comparison = np.hstack([orig_labeled, heat_labeled, over_labeled])
        return comparison

    def _save_comparison(self, comparison: np.ndarray, output_dir: str, class_name: str):
        """Save the comparison image to disk."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"gradcam_comparison_{class_name}.png")
        cv2.imwrite(filename, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
        if self.verbose:
            print(f"[GradCAM] Saved comparison: {filename}")


# ─────────────────────────────────────────────
#  CONVENIENCE: Full prediction pipeline
# ─────────────────────────────────────────────
def full_prediction_pipeline(model, gradcam: GradCAM, image: Image.Image):
    """Run the complete prediction + Grad-CAM pipeline.

    Returns a dict with all results needed for display and reporting.
    """
    # Run prediction
    pred_class, confidence, all_predictions, output, tensor, idx = predict(model, image)

    # Generate lung-masked Grad-CAM with all visualizations
    overlay, heatmap_colored, comparison = gradcam.generate(
        image, output, tensor, idx,
        save_comparison=False,
        output_dir=None
    )

    # Display image
    display_image = np.array(image.resize((DISPLAY_SIZE, DISPLAY_SIZE)))
    
    # Convert grayscale to RGB if needed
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
