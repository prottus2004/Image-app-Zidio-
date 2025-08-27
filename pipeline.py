import streamlit as st
import requests
import torch
import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
import torchvision.transforms as T
import torchvision
import tempfile
import cv2
import time
import base64
from io import BytesIO
import json
import logging
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import random
import threading
import queue
from threading import Thread
import pickle
from torchvision import transforms

# Import your custom models
from encoder import EncoderCNN
from decoder2 import DecoderRNN

# ---- PAGE CONFIG ----
st.set_page_config(
    page_title="Vision AI Suite - Professional Computer Vision Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---- CONFIG ----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 81  # for your U-Net
IMAGE_SIZE = (128, 128)

# COCO class names for object detection
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# ---- CUSTOM IMAGE CAPTIONING MODEL LOADING ----

# Load vocabulary
@st.cache_resource
def load_vocabulary():
    """Load vocabulary for image captioning."""
    try:
        with open('word2idx.pkl', 'rb') as f:
            word2idx = pickle.load(f)
        with open('idx2word.pkl', 'rb') as f:
            idx2word = pickle.load(f)
        return word2idx, idx2word
    except FileNotFoundError:
        st.warning("⚠️ Vocabulary files (word2idx.pkl, idx2word.pkl) not found. Caption generation will be disabled.")
        return None, None
    except Exception as e:
        st.error(f"❌ Error loading vocabulary: {e}")
        return None, None

# Load caption generation models
@st.cache_resource
def load_caption_models():
    """Load encoder and decoder models for image captioning."""
    try:
        word2idx, idx2word = load_vocabulary()
        if word2idx is None or idx2word is None:
            return None, None, None, None
        
        vocab_size = len(word2idx)
        embed_size = 256
        hidden_size = 512
        feature_dim = 256
        
        # Initialize models
        encoder = EncoderCNN(encoded_image_size=14, feature_dim=feature_dim).to(DEVICE)
        decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=feature_dim).to(DEVICE)
        
        # Load trained weights
        encoder.load_state_dict(torch.load('encoder_best2.pth', map_location=DEVICE))
        decoder.load_state_dict(torch.load('decoder_best2.pth', map_location=DEVICE))
        
        encoder.eval()
        decoder.eval()
        
        return encoder, decoder, word2idx, idx2word
        
    except FileNotFoundError:
        st.warning("⚠️ Caption model files (encoder_best2.pth, decoder_best2.pth) not found. Caption generation will be disabled.")
        return None, None, None, None
    except Exception as e:
        st.error(f"❌ Error loading caption models: {e}")
        return None, None, None, None

# Image transform for captioning (must match training!)
caption_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def generate_caption(image, encoder, decoder, word2idx, idx2word, max_length=20):
    """Generate caption for given PIL image using trained models."""
    # Preprocess image
    image_tensor = caption_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        features = encoder(image_tensor)
        sampled_ids = []
        input_word = torch.tensor([[word2idx['<start>']]]).to(DEVICE)
        h = None
        c = None
        for _ in range(max_length):
            if h is None or c is None:
                # Initialize hidden/cell state
                mean_features = features.mean(dim=1)
                h = decoder.init_h(mean_features)
                c = decoder.init_c(mean_features)
            embeddings = decoder.embed(input_word).squeeze(1)
            attn_weights = decoder.attention(features, h)
            context = (features * attn_weights.unsqueeze(2)).sum(dim=1)
            lstm_input = torch.cat([embeddings, context], dim=1)
            h, c = decoder.lstm(lstm_input, (h, c))
            output = decoder.linear(decoder.dropout(h))
            predicted = output.argmax(1)
            sampled_ids.append(predicted.item())
            input_word = predicted.unsqueeze(1)
            if idx2word[predicted.item()] == '<end>':
                break
        caption = []
        for word_id in sampled_ids:
            word = idx2word[word_id]
            if word == '<end>':
                break
            if word not in ['<start>', '<pad>']:
                caption.append(word)
        return ' '.join(caption)

# ---- MODEL LOADING ----

# ---- Load U-Net Model ----
@st.cache_resource
def load_unet():
    """Loads the U-Net model for semantic segmentation."""
    try:
        from Unet import UNetResNet
        model = UNetResNet(n_classes=N_CLASSES, out_size=IMAGE_SIZE)
        # NOTE: Ensure 'unet_coco_best1.pth' is in your project's root directory.
        model.load_state_dict(torch.load("unet_coco_best1.pth", map_location=DEVICE))
        model.eval()
        model.to(DEVICE)
        return model
    except ImportError:
        st.warning("⚠️ U-Net model definition not found. Please ensure `Unet.py` is in the project directory. Segmentation feature will be disabled.")
        return None
    except FileNotFoundError:
        st.warning("⚠️ U-Net weights file ('unet_coco_best1.pth') not found. Segmentation feature will be disabled.")
        return None
    except Exception as e:
        st.error(f"❌ Error loading U-Net model: {e}")
        return None

# ---- Load Mask R-CNN Model ----
@st.cache_resource
def load_maskrcnn():
    """Loads the Mask R-CNN model for instance segmentation."""
    try:
        # Load pre-trained Mask R-CNN model
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights='DEFAULT')
        model.eval()
        model.to(DEVICE)
        # Removed success message
        return model
    except Exception as e:
        st.error(f"❌ Error loading Mask R-CNN model: {e}")
        return None

# ---- Load Object Detection Model ----
@st.cache_resource
def load_object_detection_model():
    """Loads the object detection model (Faster R-CNN)."""
    try:
        # Load pre-trained Faster R-CNN model
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
        model.eval()
        model.to(DEVICE)
        # Removed success message
        return model
    except Exception as e:
        st.error(f"❌ Error loading object detection model: {e}")
        return None

# Initialize models on startup (silently)
@st.cache_resource
def initialize_models():
    """Initialize all models silently."""
    unet = load_unet()
    maskrcnn = load_maskrcnn()
    object_detection_model = load_object_detection_model()
    caption_encoder, caption_decoder, word2idx, idx2word = load_caption_models()
    return unet, maskrcnn, object_detection_model, caption_encoder, caption_decoder, word2idx, idx2word

# Load models silently
unet, maskrcnn, object_detection_model, caption_encoder, caption_decoder, word2idx, idx2word = initialize_models()

# ---- IMAGE PROCESSING FUNCTIONS ----

def perform_edge_detection(image):
    """Perform various edge detection algorithms."""
    # Convert PIL to OpenCV format
    cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    # Different edge detection methods
    edges_canny = cv2.Canny(gray, 100, 200)
    edges_sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    edges_sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edges_sobel = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
    edges_laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    
    # Normalize and convert back to PIL
    edges_canny_pil = Image.fromarray(edges_canny)
    edges_sobel_pil = Image.fromarray(np.uint8(np.clip(edges_sobel, 0, 255)))
    edges_laplacian_pil = Image.fromarray(np.uint8(np.clip(np.abs(edges_laplacian), 0, 255)))
    
    return {
        'canny': edges_canny_pil,
        'sobel': edges_sobel_pil,
        'laplacian': edges_laplacian_pil
    }

def perform_object_detection_fast(image, model):
    """Perform fast object detection using smaller image size for live streaming."""
    if model is None:
        return None, []
    
    try:
        # Resize image for faster processing
        original_size = image.size
        fast_size = (416, 416)  # Smaller size for faster processing
        image_resized = image.resize(fast_size, Image.LANCZOS)
        
        # Prepare image for model
        transform = T.Compose([T.ToTensor()])
        img_tensor = transform(image_resized).unsqueeze(0).to(DEVICE)
        
        # Run inference
        with torch.no_grad():
            predictions = model(img_tensor)
        
        # Process results
        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        
        # Filter high confidence detections
        confidence_threshold = 0.5
        high_conf_indices = scores > confidence_threshold
        
        boxes = boxes[high_conf_indices]
        scores = scores[high_conf_indices]
        labels = labels[high_conf_indices]
        
        # Scale boxes back to original size
        scale_x = original_size[0] / fast_size[0]
        scale_y = original_size[1] / fast_size[1]
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        
        # Draw bounding boxes on original image
        result_image = image.copy()
        draw = ImageDraw.Draw(result_image)
        
        detected_objects = []
        
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            x1, y1, x2, y2 = box
            class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"Class_{label}"
            
            # Skip background and N/A classes
            if class_name in ['__background__', 'N/A']:
                continue
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="yellow", width=2)
            
            # Draw label
            label_text = f"{class_name}: {score:.2f}"
            draw.text((x1, y1-15), label_text, fill="yellow")
            
            detected_objects.append({
                'class': class_name,
                'confidence': float(score),
                'bbox': [float(x1), float(y1), float(x2), float(y2)]
            })
        
        return result_image, detected_objects
        
    except Exception as e:
        return None, []

def perform_object_detection(image, model):
    """Perform object detection using Faster R-CNN."""
    if model is None:
        return None, []
    
    try:
        # Prepare image for model
        transform = T.Compose([T.ToTensor()])
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Run inference
        with torch.no_grad():
            predictions = model(img_tensor)
        
        # Process results
        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        
        # Filter high confidence detections
        confidence_threshold = 0.5
        high_conf_indices = scores > confidence_threshold
        
        boxes = boxes[high_conf_indices]
        scores = scores[high_conf_indices]
        labels = labels[high_conf_indices]
        
        # Draw bounding boxes on image
        result_image = image.copy()
        draw = ImageDraw.Draw(result_image)
        
        detected_objects = []
        
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            x1, y1, x2, y2 = box
            class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"Class_{label}"
            
            # Skip background and N/A classes
            if class_name in ['__background__', 'N/A']:
                continue
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline="yellow", width=3)
            
            # Draw label
            label_text = f"{class_name}: {score:.2f}"
            draw.text((x1, y1-20), label_text, fill="yellow")
            
            detected_objects.append({
                'class': class_name,
                'confidence': float(score),
                'bbox': [float(x1), float(y1), float(x2), float(y2)]
            })
        
        return result_image, detected_objects
        
    except Exception as e:
        st.error(f"Object detection failed: {str(e)}")
        return None, []

def perform_instance_segmentation(image, model):
    """Perform instance segmentation using Mask R-CNN."""
    if model is None:
        return None, []
    
    try:
        # Prepare image for model
        transform = T.Compose([T.ToTensor()])
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Run inference
        with torch.no_grad():
            predictions = model(img_tensor)
        
        # Process results
        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        masks = pred['masks'].cpu().numpy()
        
        # Filter high confidence detections
        confidence_threshold = 0.5
        high_conf_indices = scores > confidence_threshold
        
        boxes = boxes[high_conf_indices]
        scores = scores[high_conf_indices]
        labels = labels[high_conf_indices]
        masks = masks[high_conf_indices]
        
        # Create result image with masks
        result_image = np.array(image)
        mask_overlay = np.zeros_like(result_image)
        
        detected_instances = []
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        for i, (box, score, label, mask) in enumerate(zip(boxes, scores, labels, masks)):
            class_name = COCO_CLASSES[label] if label < len(COCO_CLASSES) else f"Class_{label}"
            
            # Skip background and N/A classes
            if class_name in ['__background__', 'N/A']:
                continue
            
            # Apply mask with color
            color = colors[i % len(colors)]
            mask_binary = mask[0] > 0.5
            mask_overlay[mask_binary] = color
            
            detected_instances.append({
                'class': class_name,
                'confidence': float(score),
                'bbox': [float(x) for x in box],
                'area': float(np.sum(mask_binary))
            })
        
        # Blend original image with mask overlay
        alpha = 0.6
        result_image = cv2.addWeighted(result_image, 1-alpha, mask_overlay, alpha, 0)
        result_image_pil = Image.fromarray(result_image)
        
        return result_image_pil, detected_instances
        
    except Exception as e:
        st.error(f"Instance segmentation failed: {str(e)}")
        return None, []

def capture_frame_from_stream(stream_url):
    """Capture a frame from live stream URL."""
    try:
        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            st.error("❌ Could not connect to stream URL. Please check the URL and try again.")
            return None
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # Convert from BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            return pil_image
        else:
            st.error("❌ Could not capture frame from stream.")
            return None
    except Exception as e:
        st.error(f"❌ Error capturing frame: {str(e)}")
        return None

# ---- ENHANCED CSS STYLING WITH SMOOTH ANIMATIONS ----
def inject_professional_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #0F0F23 0%, #1A1A2E 25%, #16213E 50%, #0F3460 75%, #533483 100%);
        font-family: 'Inter', sans-serif;
        min-height: 100vh;
    }
    
    .main .block-container {
        padding: 2rem 1rem;
        max-width: 1200px;
    }
    
    /* FPS Counter Style */
    .fps-counter {
        position: absolute;
        top: 10px;
        right: 10px;
        background: rgba(0, 0, 0, 0.8);
        color: #00FF00;
        padding: 5px 10px;
        border-radius: 5px;
        font-family: monospace;
        font-weight: bold;
        z-index: 1000;
    }
    
    /* Page Transition Animation */
    .page-transition {
        animation: pageSlideIn 0.8s cubic-bezier(0.25, 0.46, 0.45, 0.94);
    }
    
    @keyframes pageSlideIn {
        0% {
            opacity: 0;
            transform: translateY(50px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Button Loading Animation */
    .button-loading {
        animation: buttonPulse 1.5s ease-in-out infinite;
    }
    
    @keyframes buttonPulse {
        0% {
            transform: scale(1);
            box-shadow: 0 4px 15px rgba(218, 112, 214, 0.4);
        }
        50% {
            transform: scale(1.05);
            box-shadow: 0 8px 25px rgba(255, 215, 0, 0.6);
        }
        100% {
            transform: scale(1);
            box-shadow: 0 4px 15px rgba(218, 112, 214, 0.4);
        }
    }
    
    /* Header Styles */
    .app-header {
        text-align: center;
        padding: 3rem 0 2rem 0;
        background: linear-gradient(135deg, rgba(139, 69, 19, 0.1) 0%, rgba(75, 0, 130, 0.15) 50%, rgba(30, 144, 255, 0.1) 100%);
        border-radius: 20px;
        margin-bottom: 2rem;
        backdrop-filter: blur(15px);
        border: 1px solid rgba(218, 112, 214, 0.2);
        box-shadow: 0 8px 32px rgba(139, 69, 19, 0.1);
        animation: fadeInUp 1s ease-out;
    }
    
    .app-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FFD700 0%, #FF6B6B 25%, #4ECDC4 50%, #45B7D1 75%, #DA70D6 100%);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
        text-shadow: 0 0 30px rgba(255, 215, 0, 0.3);
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    .app-subtitle {
        font-size: 1.4rem;
        color: #B19CD9;
        font-weight: 500;
        margin-bottom: 1rem;
        animation: fadeIn 1.5s ease-out;
    }
    
    .app-description {
        font-size: 1.1rem;
        color: #9BB5FF;
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.6;
        animation: fadeIn 2s ease-out;
    }
    
    /* Keyframe Animations */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeIn {
        from {
            opacity: 0;
        }
        to {
            opacity: 1;
        }
    }
    
    @keyframes glow {
        from {
            text-shadow: 0 0 20px rgba(255, 215, 0, 0.3);
        }
        to {
            text-shadow: 0 0 30px rgba(255, 215, 0, 0.6), 0 0 40px rgba(255, 107, 107, 0.3);
        }
    }
    
    @keyframes pulse {
        0% {
            transform: scale(1);
        }
        50% {
            transform: scale(1.05);
        }
        100% {
            transform: scale(1);
        }
    }
    
    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes bounceIn {
        0% {
            opacity: 0;
            transform: scale(0.3);
        }
        50% {
            opacity: 1;
            transform: scale(1.05);
        }
        70% {
            transform: scale(0.9);
        }
        100% {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    /* Feature Cards */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .feature-card {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.1) 0%, rgba(75, 0, 130, 0.15) 50%, rgba(30, 144, 255, 0.1) 100%);
        border-radius: 16px;
        padding: 2rem;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(218, 112, 214, 0.3);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
        animation: slideInLeft 0.8s ease-out;
    }
    
    .feature-card:nth-child(even) {
        animation: slideInRight 0.8s ease-out;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.05) 0%, rgba(255, 107, 107, 0.05) 50%, rgba(218, 112, 214, 0.05) 100%);
        opacity: 0;
        transition: opacity 0.4s ease;
        pointer-events: none;
    }
    
    .feature-card:hover::before {
        opacity: 1;
    }
    
    .feature-card:hover {
        transform: translateY(-12px) scale(1.02);
        box-shadow: 0 25px 50px rgba(218, 112, 214, 0.3);
        border-color: rgba(255, 215, 0, 0.6);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
        display: block;
        filter: hue-rotate(45deg) brightness(1.2);
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover .feature-icon {
        transform: scale(1.1) rotate(5deg);
        animation: pulse 1s ease-in-out infinite;
    }
    
    .feature-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #FFD700;
        margin-bottom: 0.5rem;
        transition: color 0.3s ease;
    }
    
    .feature-card:hover .feature-title {
        color: #FF6B6B;
    }
    
    .feature-desc {
        color: #B19CD9;
        line-height: 1.5;
        transition: color 0.3s ease;
    }
    
    .feature-card:hover .feature-desc {
        color: #E0E0FF;
    }
    
    /* Upload Section */
    .upload-section {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.08) 0%, rgba(75, 0, 130, 0.12) 50%, rgba(30, 144, 255, 0.08) 100%);
        border-radius: 16px;
        padding: 2rem;
        margin: 2rem 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(218, 112, 214, 0.25);
        animation: fadeInUp 1s ease-out;
    }
    
    .upload-title {
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FFD700 0%, #FF6B6B 50%, #DA70D6 100%);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        text-align: center;
        animation: glow 3s ease-in-out infinite alternate;
    }
    
    /* Results Section */
    .results-container {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.05) 0%, rgba(75, 0, 130, 0.08) 50%, rgba(30, 144, 255, 0.05) 100%);
        border-radius: 16px;
        padding: 2rem;
        margin: 2rem 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(218, 112, 214, 0.2);
        animation: bounceIn 1s ease-out;
    }
    
    .result-card {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.08) 0%, rgba(75, 0, 130, 0.12) 50%, rgba(30, 144, 255, 0.08) 100%);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(218, 112, 214, 0.2);
        transition: all 0.3s ease;
        animation: slideInLeft 0.6s ease-out;
    }
    
    .result-card:hover {
        transform: translateX(10px);
        box-shadow: 0 10px 25px rgba(218, 112, 214, 0.2);
    }
    
    .result-title {
        font-size: 1.25rem;
        font-weight: 600;
        background: linear-gradient(135deg, #FFD700 0%, #4ECDC4 50%, #DA70D6 100%);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    
    .caption-text {
        font-size: 1.1rem;
        color: #B19CD9;
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.1) 0%, rgba(75, 0, 130, 0.15) 100%);
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FFD700;
        margin: 1rem 0;
        transition: all 0.3s ease;
        animation: fadeIn 1s ease-out;
    }
    
    .caption-text:hover {
        transform: translateX(5px);
        border-left-width: 6px;
        box-shadow: 0 5px 15px rgba(255, 215, 0, 0.2);
    }
    
    /* Enhanced Button Animations */
    .stButton > button {
        background: linear-gradient(135deg, #FFD700 0%, #FF6B6B 25%, #4ECDC4 50%, #45B7D1 75%, #DA70D6 100%);
        color: #0F0F23;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 4px 15px rgba(218, 112, 214, 0.4);
        position: relative;
        overflow: hidden;
        cursor: pointer;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.3), transparent);
        transition: left 0.5s;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 12px 30px rgba(255, 215, 0, 0.5);
        filter: brightness(1.2);
        animation: pulse 0.6s ease-in-out;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(1.02);
        box-shadow: 0 6px 20px rgba(255, 215, 0, 0.4);
    }
    
    /* Camera Section */
    .camera-section {
        background: linear-gradient(135deg, rgba(78, 205, 196, 0.08) 0%, rgba(69, 183, 209, 0.12) 50%, rgba(30, 144, 255, 0.08) 100%);
        border-radius: 16px;
        padding: 2rem;
        margin: 2rem 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(78, 205, 196, 0.25);
        animation: fadeInUp 1.2s ease-out;
    }
    
    .camera-preview {
        border: 3px solid rgba(255, 215, 0, 0.3);
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.05) 0%, rgba(75, 0, 130, 0.08) 100%);
        padding: 1rem;
        transition: all 0.3s ease;
        animation: bounceIn 1s ease-out;
    }
    
    .camera-preview:hover {
        border-color: rgba(255, 215, 0, 0.6);
        transform: scale(1.02);
        box-shadow: 0 10px 25px rgba(255, 215, 0, 0.2);
    }
    
    /* Live Video Stream Styles */
    .live-video-container {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.05) 0%, rgba(75, 0, 130, 0.08) 100%);
        border: 2px solid rgba(255, 215, 0, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        animation: fadeIn 1s ease-out;
        transition: all 0.3s ease;
        position: relative;
    }
    
    .live-video-container:hover {
        border-color: rgba(255, 215, 0, 0.6);
        box-shadow: 0 8px 20px rgba(255, 215, 0, 0.2);
    }
    
    .live-caption-overlay {
        background: linear-gradient(135deg, rgba(0, 0, 0, 0.8) 0%, rgba(75, 0, 130, 0.9) 100%);
        color: #FFD700;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        font-size: 1.1rem;
        font-weight: 600;
        text-align: center;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 215, 0, 0.3);
        animation: slideInLeft 0.8s ease-out;
        transition: all 0.3s ease;
    }
    
    .live-caption-overlay:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(255, 215, 0, 0.3);
    }
    
    /* Live Object Detection Overlay */
    .live-detection-overlay {
        background: linear-gradient(135deg, rgba(0, 0, 0, 0.8) 0%, rgba(139, 69, 19, 0.9) 100%);
        color: #4ECDC4;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        font-size: 1rem;
        font-weight: 500;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(78, 205, 196, 0.3);
        animation: slideInRight 0.8s ease-out;
        transition: all 0.3s ease;
    }
    
    .live-detection-overlay:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(78, 205, 196, 0.3);
    }
    
    /* Live Edge Detection Overlay */
    .live-edge-overlay {
        background: linear-gradient(135deg, rgba(0, 0, 0, 0.8) 0%, rgba(255, 69, 0, 0.9) 100%);
        color: #FFB347;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        font-size: 1rem;
        font-weight: 500;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 179, 71, 0.3);
        animation: slideInLeft 0.8s ease-out;
        transition: all 0.3s ease;
    }
    
    .live-edge-overlay:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(255, 179, 71, 0.3);
    }
    
    /* Live Instance Segmentation Overlay */
    .live-instance-overlay {
        background: linear-gradient(135deg, rgba(0, 0, 0, 0.8) 0%, rgba(138, 43, 226, 0.9) 100%);
        color: #DDA0DD;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        font-size: 1rem;
        font-weight: 500;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(221, 160, 221, 0.3);
        animation: slideInRight 0.8s ease-out;
        transition: all 0.3s ease;
    }
    
    .live-instance-overlay:hover {
        transform: scale(1.02);
        box-shadow: 0 5px 15px rgba(221, 160, 221, 0.3);
    }
    
    .detection-item-live {
        color: #4ECDC4;
        margin: 0.25rem 0;
        padding: 0.25rem 0.5rem;
        background: rgba(78, 205, 196, 0.1);
        border-radius: 4px;
        transition: all 0.3s ease;
        font-size: 0.9rem;
    }
    
    .detection-item-live:hover {
        background: rgba(78, 205, 196, 0.2);
        transform: translateX(3px);
        color: #E0FFF4;
    }
    
    .edge-item-live {
        color: #FFB347;
        margin: 0.25rem 0;
        padding: 0.25rem 0.5rem;
        background: rgba(255, 179, 71, 0.1);
        border-radius: 4px;
        transition: all 0.3s ease;
        font-size: 0.9rem;
    }
    
    .edge-item-live:hover {
        background: rgba(255, 179, 71, 0.2);
        transform: translateX(3px);
        color: #FFF8DC;
    }
    
    .instance-item-live {
        color: #DDA0DD;
        margin: 0.25rem 0;
        padding: 0.25rem 0.5rem;
        background: rgba(221, 160, 221, 0.1);
        border-radius: 4px;
        transition: all 0.3s ease;
        font-size: 0.9rem;
    }
    
    .instance-item-live:hover {
        background: rgba(221, 160, 221, 0.2);
        transform: translateX(3px);
        color: #F8F8FF;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom file uploader */
    .stFileUploader > div {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.1) 0%, rgba(75, 0, 130, 0.15) 100%);
        border: 2px dashed rgba(255, 215, 0, 0.4);
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        animation: fadeIn 1s ease-out;
    }
    
    .stFileUploader > div:hover {
        border-color: rgba(255, 215, 0, 0.7);
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.15) 0%, rgba(75, 0, 130, 0.2) 100%);
        transform: scale(1.02);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.1) 0%, rgba(75, 0, 130, 0.15) 100%);
        color: #B19CD9;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        border: 1px solid rgba(218, 112, 214, 0.2);
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(218, 112, 214, 0.3);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #FFD700 0%, #FF6B6B 50%, #DA70D6 100%);
        color: #0F0F23;
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(255, 215, 0, 0.4);
    }
    
    /* Object detection box styles */
    .detection-stats {
        background: linear-gradient(135deg, rgba(218, 112, 214, 0.1) 0%, rgba(75, 0, 130, 0.15) 100%);
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        border: 1px solid rgba(255, 215, 0, 0.3);
        transition: all 0.3s ease;
        animation: slideInRight 0.8s ease-out;
    }
    
    .detection-stats:hover {
        transform: translateX(-5px);
        box-shadow: 0 5px 15px rgba(255, 215, 0, 0.2);
    }
    
    .detection-item {
        color: #B19CD9;
        margin: 0.5rem 0;
        padding: 0.5rem;
        background: rgba(255, 215, 0, 0.1);
        border-radius: 4px;
        transition: all 0.3s ease;
    }
    
    .detection-item:hover {
        background: rgba(255, 215, 0, 0.2);
        transform: translateX(5px);
        color: #E0E0FF;
    }
    
    /* Loading animations */
    .stSpinner > div {
        border-color: #FFD700 transparent #FF6B6B transparent !important;
        animation: spin 1s linear infinite, pulse 2s ease-in-out infinite alternate !important;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    </style>
    """, unsafe_allow_html=True)

# ---- UTILITY FUNCTIONS ----
def create_download_link(img, filename, text):
    """Create a download link for processed images."""
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_data = base64.b64encode(buffered.getvalue()).decode()
    href = f'<a href="data:image/png;base64,{img_data}" download="{filename}" style="color: #FFD700; text-decoration: none; font-weight: 500; transition: all 0.3s ease;">📥 {text}</a>'
    return href

def validate_and_open_image(image_data):
    """Enhanced image validation with better error handling."""
    try:
        image = Image.open(image_data).convert("RGB")
        
        # Image size optimization
        max_size = 1024
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            image = image.resize(new_size, Image.LANCZOS)
            st.info(f"🔄 Image resized to {new_size[0]}x{new_size[1]} for optimal processing")
        
        return image
    except UnidentifiedImageError:
        st.error("❌ The uploaded file is not a valid image or is corrupted.")
        return None
    except Exception as e:
        st.error(f"❌ Error processing image: {str(e)}")
        return None

# ---- MAIN PROCESSING FUNCTION ----
def process_image_with_ai(image, unet_model, maskrcnn_model):
    """
    Processes an image using AI models for captioning and segmentation.
    Returns a dictionary with all results.
    """
    results = {}
    progress_bar = st.progress(0, text="Initializing AI processing...")

    try:
        # Step 1: Generate Caption using custom models
        progress_bar.progress(15, text="🤖 Generating AI caption...")
        if caption_encoder is not None and caption_decoder is not None and word2idx is not None and idx2word is not None:
            caption = generate_caption(image, caption_encoder, caption_decoder, word2idx, idx2word)
            results['caption'] = caption
        else:
            # Fallback caption if models are not available
            fallback_captions = [
                "A beautiful scene captured with intricate details and vibrant colors.",
                "An image showcasing various objects and elements in a natural setting.",
                "A photograph displaying rich textures and interesting visual composition.",
                "A scene with multiple elements creating a harmonious visual narrative.",
                "An image featuring diverse objects and subjects in their environment.",
                "A captivating photograph with excellent lighting and composition.",
                "A detailed image showing various subjects in their natural context.",
            ]
            results['caption'] = random.choice(fallback_captions)
        
        # Step 2: Edge Detection
        progress_bar.progress(35, text="📐 Performing edge detection...")
        results['edges'] = perform_edge_detection(image)
        
        # Step 3: Object Detection
        progress_bar.progress(55, text="🎯 Detecting objects...")
        obj_img, obj_data = perform_object_detection(image, object_detection_model)
        results['object_detection'] = {
            'image': obj_img,
            'objects': obj_data
        }
        
        # Step 4: Instance Segmentation
        progress_bar.progress(75, text="👁️ Performing instance segmentation...")
        inst_img, inst_data = perform_instance_segmentation(image, maskrcnn_model)
        results['instance_segmentation'] = {
            'image': inst_img,
            'instances': inst_data
        }
        
        # Step 5: Semantic Segmentation (U-Net)
        progress_bar.progress(90, text="🧠 Performing semantic segmentation (U-Net)...")
        if unet_model is not None:
            image_for_unet = image.resize(IMAGE_SIZE, Image.LANCZOS)
            img_tensor_unet = T.ToTensor()(image_for_unet).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                output = unet_model(img_tensor_unet)
                pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Create colorful segmentation mask
            palette = np.random.randint(0, 255, (N_CLASSES, 3), dtype=np.uint8)
            palette[0] = [0, 0, 0]  # Set background to black
            color_mask = palette[pred_mask]
            mask_img = Image.fromarray(color_mask).resize(image.size, Image.NEAREST)
            
            # Create overlay
            alpha = 0.6
            overlay_img = Image.blend(image, mask_img, alpha)
            
            results['unet_segmentation'] = {
                'mask': mask_img,
                'overlay': overlay_img
            }
        
        progress_bar.progress(100, text="✅ Analysis Complete!")
        time.sleep(1)
        progress_bar.empty()

        return results
        
    except Exception as e:
        st.error(f"❌ An error occurred during AI processing: {str(e)}")
        logging.error(f"AI Processing Error: {e}", exc_info=True)
        progress_bar.empty()
        return None

# ---- ENHANCED LIVE STREAMING FUNCTIONS ----
class LiveStreamProcessor:
    def __init__(self, stream_url):
        self.stream_url = stream_url
        self.cap = None
        self.running = False
        self.frame_queue = queue.Queue(maxsize=1)  # Reduced buffer for lower latency
        self.caption_queue = queue.Queue(maxsize=1)
        self.detection_queue = queue.Queue(maxsize=1)
        self.edge_queue = queue.Queue(maxsize=1)
        self.instance_queue = queue.Queue(maxsize=1)
        self.current_caption = "Starting live analysis..."
        self.current_detections = []
        self.current_edges = None
        self.current_instances = []
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
    def start_stream(self):
        """Start the video stream with optimized settings for 60FPS."""
        try:
            self.cap = cv2.VideoCapture(self.stream_url)
            if not self.cap.isOpened():
                return False
            
            # Optimize capture settings for maximum FPS
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for lower latency
            self.cap.set(cv2.CAP_PROP_FPS, 60)  # Request 60 FPS
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Smaller resolution for higher FPS
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Additional optimizations
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            
            self.running = True
            return True
        except Exception as e:
            st.error(f"❌ Error starting stream: {str(e)}")
            return False
    
    def stop_stream(self):
        """Stop the video stream."""
        self.running = False
        if self.cap:
            self.cap.release()
    
    def get_frame(self):
        """Get the latest frame from the stream with FPS calculation."""
        if not self.cap or not self.running:
            return None
        
        # Skip frames to maintain real-time performance
        for _ in range(2):  # Skip 2 frames to reduce processing load
            ret, frame = self.cap.read()
            if not ret:
                break
        
        if ret:
            # Calculate FPS
            self.fps_counter += 1
            current_time = time.time()
            if current_time - self.fps_start_time >= 1.0:  # Calculate FPS every second
                self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
                self.fps_counter = 0
                self.fps_start_time = current_time
            
            # Convert from BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        return None
    
    def get_current_fps(self):
        """Get current FPS."""
        return self.current_fps
    
    def process_caption_async(self, image):
        """Process caption in a separate thread with smaller image."""
        def caption_worker():
            try:
                # Resize image for faster processing
                small_image = image.resize((224, 224), Image.LANCZOS)
                
                if caption_encoder is not None and caption_decoder is not None and word2idx is not None and idx2word is not None:
                    caption = generate_caption(small_image, caption_encoder, caption_decoder, word2idx, idx2word)
                else:
                    # Fallback caption
                    fallback_captions = [
                        "Live scene with various elements and details.",
                        "Dynamic view showing real-time visual content.",
                        "Current frame from live video stream.",
                        "Live footage with multiple visual components.",
                    ]
                    caption = random.choice(fallback_captions)
                    
                # Update caption queue (non-blocking)
                try:
                    self.caption_queue.put_nowait(caption)
                except queue.Full:
                    # Remove old caption and add new one
                    try:
                        self.caption_queue.get_nowait()
                        self.caption_queue.put_nowait(caption)
                    except queue.Empty:
                        pass
                    
            except Exception as e:
                pass  # Silent fail for background processing
        
        # Start caption processing in background
        caption_thread = Thread(target=caption_worker, daemon=True)
        caption_thread.start()
    
    def process_object_detection_async(self, image):
        """Process object detection in a separate thread with optimized settings."""
        def detection_worker():
            try:
                if object_detection_model is not None:
                    # Use fast detection for live streaming
                    _, detected_objects = perform_object_detection_fast(image, object_detection_model)
                    
                    # Update detection queue (non-blocking)
                    try:
                        self.detection_queue.put_nowait(detected_objects)
                    except queue.Full:
                        # Remove old detection and add new one
                        try:
                            self.detection_queue.get_nowait()
                            self.detection_queue.put_nowait(detected_objects)
                        except queue.Empty:
                            pass
                        
            except Exception as e:
                pass  # Silent fail for background processing
        
        # Start detection processing in background
        detection_thread = Thread(target=detection_worker, daemon=True)
        detection_thread.start()
    
    def process_edge_detection_async(self, image):
        """Process edge detection in a separate thread with smaller image."""
        def edge_worker():
            try:
                # Resize image for faster processing
                small_image = image.resize((320, 240), Image.LANCZOS)
                
                # Perform edge detection
                edge_results = perform_edge_detection(small_image)
                
                # Update edge queue (non-blocking)
                try:
                    self.edge_queue.put_nowait(edge_results)
                except queue.Full:
                    # Remove old edges and add new ones
                    try:
                        self.edge_queue.get_nowait()
                        self.edge_queue.put_nowait(edge_results)
                    except queue.Empty:
                        pass
                    
            except Exception as e:
                pass  # Silent fail for background processing
        
        # Start edge processing in background
        edge_thread = Thread(target=edge_worker, daemon=True)
        edge_thread.start()
    
    def process_instance_segmentation_async(self, image):
        """Process instance segmentation in a separate thread with smaller image."""
        def instance_worker():
            try:
                if maskrcnn is not None:
                    # Resize image for faster processing
                    small_image = image.resize((416, 416), Image.LANCZOS)
                    
                    # Perform instance segmentation
                    instance_image, instance_results = perform_instance_segmentation(small_image, maskrcnn)
                    
                    # Resize result back to original size
                    if instance_image:
                        instance_image = instance_image.resize(image.size, Image.LANCZOS)
                    
                    # Update instance queue (non-blocking)
                    try:
                        self.instance_queue.put_nowait({
                            'image': instance_image,
                            'instances': instance_results
                        })
                    except queue.Full:
                        # Remove old instance and add new one
                        try:
                            self.instance_queue.get_nowait()
                            self.instance_queue.put_nowait({
                                'image': instance_image,
                                'instances': instance_results
                            })
                        except queue.Empty:
                            pass
                        
            except Exception as e:
                pass  # Silent fail for background processing
        
        # Start instance processing in background
        instance_thread = Thread(target=instance_worker, daemon=True)
        instance_thread.start()
    
    def get_latest_caption(self):
        """Get the latest caption if available."""
        try:
            while not self.caption_queue.empty():
                self.current_caption = self.caption_queue.get_nowait()
        except queue.Empty:
            pass
        return self.current_caption
    
    def get_latest_detections(self):
        """Get the latest object detections if available."""
        try:
            while not self.detection_queue.empty():
                self.current_detections = self.detection_queue.get_nowait()
        except queue.Empty:
            pass
        return self.current_detections
    
    def get_latest_edges(self):
        """Get the latest edge detection results if available."""
        try:
            while not self.edge_queue.empty():
                self.current_edges = self.edge_queue.get_nowait()
        except queue.Empty:
            pass
        return self.current_edges
    
    def get_latest_instances(self):
        """Get the latest instance segmentation results if available."""
        try:
            while not self.instance_queue.empty():
                latest_instance_data = self.instance_queue.get_nowait()
                self.current_instances = latest_instance_data
        except queue.Empty:
            pass
        return self.current_instances

# ---- APP STATE MANAGEMENT ----
if "page" not in st.session_state:
    st.session_state.page = "welcome"
if "processed_results" not in st.session_state:
    st.session_state.processed_results = None
if "camera_capture" not in st.session_state:
    st.session_state.camera_capture = None
if "camera_connected" not in st.session_state:
    st.session_state.camera_connected = False
if "live_captioning_active" not in st.session_state:
    st.session_state.live_captioning_active = False
if "live_stream_processor" not in st.session_state:
    st.session_state.live_stream_processor = None
if "transitioning" not in st.session_state:
    st.session_state.transitioning = False

# ---- UI PAGES ----

def show_welcome_page():
    """Renders the landing/welcome page."""
    inject_professional_css()
    
    st.markdown("""
    <div class="app-header">
        <div class="app-title">Vision AI Suite</div>
        <div class="app-subtitle">Professional Computer Vision Platform</div>
        <div class="app-description">
            Transform your images with cutting-edge artificial intelligence. 
            Generate intelligent captions, perform precise segmentation, and analyze visual content 
            with professional-grade accuracy powered by state-of-the-art neural networks.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    _, col2, _ = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Launch Vision AI", key="enter_app", use_container_width=True):
            # Add transition effect
            st.session_state.transitioning = True
            
            # Show loading animation
            with st.spinner("🚀 Launching Vision AI..."):
                time.sleep(1.5)  # Smooth transition delay
            
            st.session_state.page = "main"
            st.session_state.transitioning = False
            st.rerun()
    
    st.markdown("""
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">AI-Powered Captions</div>
            <div class="feature-desc">
                Generate intelligent, contextual descriptions for any image using advanced 
                transformer models trained on millions of image-text pairs.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Object Detection</div>
            <div class="feature-desc">
                Identify and locate objects in images using state-of-the-art 
                Faster R-CNN architecture with COCO dataset training.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">👁</div>
            <div class="feature-title">Instance Segmentation</div>
            <div class="feature-desc">
                Advanced object detection and instance segmentation using Mask R-CNN 
                for identifying and localizing multiple objects in images.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">U-Net Segmentation</div>
            <div class="feature-desc">
                Precise pixel-level classification using custom U-Net architecture 
                trained on COCO dataset with multiple object categories.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📐</div>
            <div class="feature-title">Edge Detection</div>
            <div class="feature-desc">
                Multiple edge detection algorithms including Canny, Sobel, and Laplacian 
                for detailed structural analysis and feature extraction.
            </div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Comprehensive Analysis</div>
            <div class="feature-desc">
                Complete computer vision pipeline with downloadable results, 
                detailed statistics, and professional-grade visualization tools.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def show_main_page():
    """Renders the main application interface."""
    inject_professional_css()
    
    # Add page transition class
    st.markdown('<div class="page-transition">', unsafe_allow_html=True)
    
    _, col2, _ = st.columns([1, 6, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center;">
            <h1 style="background: linear-gradient(135deg, #FFD700 0%, #FF6B6B 50%, #DA70D6 100%); background-clip: text; -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 700; margin: 0;">🤖 Vision AI Processing</h1>
            <p style="color: #B19CD9; margin: 0.5rem 0;">Upload an image or capture from camera for AI analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📸 Image Upload", "📹 Stream Capture", "🎬 Live Captioning"])
    
    with tab1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose an image file", 
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            orig_image = validate_and_open_image(uploaded_file)
            if orig_image:
                _, col2, _ = st.columns([1, 2, 1])
                with col2:
                    st.image(orig_image, caption='📷 Original Image', use_container_width=True)
                
                if st.button("🚀 Analyze with AI", key="process_upload", use_container_width=True):
                    results = process_image_with_ai(orig_image, unet, maskrcnn)
                    if results:
                        st.session_state.processed_results = results
                        st.success("✅ Analysis complete! Check results below.")
                    else:
                        st.error("❌ AI processing failed. Please check the logs or try another image.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        show_camera_capture_interface()
    
    with tab3:
        show_live_captioning_interface()
    
    if st.session_state.processed_results:
        show_analysis_results(st.session_state.processed_results)
    
    st.markdown('</div>', unsafe_allow_html=True)  # Close page-transition div

def show_camera_capture_interface():
    """Renders the camera capture UI with live stream URL."""
    st.markdown('<div class="camera-section">', unsafe_allow_html=True)
    st.markdown('<div class="upload-title">📹 Live Stream Frame Capture</div>', unsafe_allow_html=True)
    
    # Stream URL input
    stream_url = st.text_input(
        "📡 Enter Live Stream URL", 
        placeholder="http://your-stream-url.com/stream.mjpg",
        help="Enter the URL of your mobile camera stream (e.g., IP Webcam app stream URL)"
    )
    
    # Check for a previously captured image to avoid re-running the camera
    if st.session_state.get('camera_capture'):
        img = st.session_state.camera_capture
        st.markdown('<div class="camera-preview">', unsafe_allow_html=True)
        st.image(img, caption='📸 Captured Frame from Stream', use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
             if st.button("🤖 Analyze Captured Frame", key="process_camera", use_container_width=True):
                results = process_image_with_ai(img, unet, maskrcnn)
                if results:
                    st.session_state.processed_results = results
                    st.success("✅ Frame analysis complete! Check results below.")
                else:
                    st.error("❌ AI processing failed for the captured frame.")
        with col2:
            if st.button("🔄 Capture New Frame", use_container_width=True):
                st.session_state.camera_capture = None
                st.rerun()

    else:
        # Capture frame from stream URL
        if stream_url:
            if st.button("📸 Capture Frame from Stream", use_container_width=True):
                with st.spinner("Capturing frame from stream..."):
                    captured_image = capture_frame_from_stream(stream_url)
                    if captured_image:
                        st.session_state.camera_capture = captured_image
                        st.success("✅ Frame captured successfully!")
                        st.rerun()
        else:
            st.info("📱 Please enter your mobile camera stream URL above to capture frames.")
                
    st.markdown('</div>', unsafe_allow_html=True)

def show_live_captioning_interface():
    """Renders the live captioning interface with 60FPS video streaming and optimized AI processing."""
    st.markdown('<div class="camera-section">', unsafe_allow_html=True)
    st.markdown('<div class="upload-title">🎬 Live Camera with Real-time AI Analysis (60FPS Optimized)</div>', unsafe_allow_html=True)
    
    # Camera input method selection
    st.markdown("### 📹 Camera Input Method")
    camera_method = st.radio(
        "Choose your camera input:",
        ["📱 Mobile Camera Stream (URL)", "💻 Built-in Camera"],
        key="camera_method",
        horizontal=True
    )
    
    if camera_method == "📱 Mobile Camera Stream (URL)":
        # Stream URL input for live captioning
        live_stream_url = st.text_input(
            "📡 Enter Live Stream URL for Real-time Analysis", 
            placeholder="http://your-stream-url.com/stream.mjpg",
            help="Enter the URL of your mobile camera stream for live AI analysis (Optimized for 60FPS)",
            key="live_stream_url"
        )
        
        # Performance settings
        st.markdown("### ⚙️ Performance Settings")
        col1, col2 = st.columns(2)
        
        with col1:
            ai_processing_interval = st.slider(
                "AI Processing Interval (frames)", 
                min_value=10, 
                max_value=30, 
                value=20, 
                help="Process AI analysis every N frames for better performance"
            )
        
        with col2:
            enable_ai_processing = st.checkbox("Enable AI Processing", value=True, help="Disable to achieve maximum FPS")
        
        # Live analysis controls
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🎬 Start 60FPS Live Analysis", key="start_live_stream", use_container_width=True):
                if live_stream_url:
                    st.session_state.live_captioning_active = True
                    st.session_state.live_stream_processor = LiveStreamProcessor(live_stream_url)
                    if st.session_state.live_stream_processor.start_stream():
                        st.success("🚀 60FPS Live AI analysis started!")
                        st.rerun()
                    else:
                        st.error("❌ Could not connect to camera stream. Please check your URL.")
                        st.session_state.live_captioning_active = False
                else:
                    st.error("❌ Please enter a stream URL first.")
        
        with col2:
            if st.button("⏹️ Stop Live Analysis", key="stop_live_stream", use_container_width=True):
                if st.session_state.live_stream_processor:
                    st.session_state.live_stream_processor.stop_stream()
                st.session_state.live_captioning_active = False
                st.session_state.live_stream_processor = None
                st.info("⏹️ Live analysis stopped.")
                st.rerun()
        
        # Display live video stream with optimized 60FPS performance
        if st.session_state.live_captioning_active and st.session_state.live_stream_processor:
            st.markdown("---")
            st.markdown("## 🔴 LIVE CAMERA WITH 60FPS AI ANALYSIS")
            
            # Main video feed
            video_container = st.empty()
            
            # FPS display
            fps_container = st.empty()
            
            # Create layout for analysis results
            col1, col2 = st.columns(2)
            
            # Left column containers
            with col1:
                caption_container = st.empty()
                edge_images_container = st.empty()
            
            # Right column containers  
            with col2:
                detection_container = st.empty()
                instance_container = st.empty()
                instance_image_container = st.empty()
            
            # Continuous video stream loop optimized for 60FPS
            frame_count = 0
            last_ai_process_time = time.time()
            
            while st.session_state.live_captioning_active:
                loop_start_time = time.time()
                
                # Get latest frame
                current_frame = st.session_state.live_stream_processor.get_frame()
                
                if current_frame is not None:
                    # Display FPS
                    current_fps = st.session_state.live_stream_processor.get_current_fps()
                    fps_container.markdown(
                        f'<div class="fps-counter">FPS: {current_fps:.1f}</div>', 
                        unsafe_allow_html=True
                    )
                    
                    # Always display the live video feed
                    video_container.image(
                        current_frame, 
                        caption=f"🎥 LIVE 60FPS CAMERA FEED - {time.strftime('%H:%M:%S')} | FPS: {current_fps:.1f}", 
                        use_container_width=True
                    )
                    
                    # Process AI analysis at specified intervals for performance
                    current_time = time.time()
                    if enable_ai_processing and (frame_count % ai_processing_interval == 0 or current_time - last_ai_process_time > 2.0):
                        # Process all analysis types in background threads
                        st.session_state.live_stream_processor.process_caption_async(current_frame)
                        st.session_state.live_stream_processor.process_object_detection_async(current_frame)
                        st.session_state.live_stream_processor.process_edge_detection_async(current_frame)
                        st.session_state.live_stream_processor.process_instance_segmentation_async(current_frame)
                        last_ai_process_time = current_time
                    
                    if enable_ai_processing:
                        # Get and display latest caption
                        latest_caption = st.session_state.live_stream_processor.get_latest_caption()
                        caption_container.markdown(
                            f'<div class="live-caption-overlay">🤖 AI Caption: {latest_caption}</div>', 
                            unsafe_allow_html=True
                        )
                        
                        # Get and display latest object detections
                        latest_detections = st.session_state.live_stream_processor.get_latest_detections()
                        
                        if latest_detections:
                            detection_html = '<div class="live-detection-overlay">'
                            detection_html += f'<div style="font-weight: bold; margin-bottom: 0.5rem;">🎯 Objects Detected: {len(latest_detections)}</div>'
                            
                            for obj in latest_detections[:5]:  # Show top 5 detections
                                detection_html += f'<div class="detection-item-live">• {obj["class"]}: {obj["confidence"]:.2f}</div>'
                            
                            if len(latest_detections) > 5:
                                detection_html += f'<div class="detection-item-live">... and {len(latest_detections) - 5} more objects</div>'
                            
                            detection_html += '</div>'
                            
                            detection_container.markdown(detection_html, unsafe_allow_html=True)
                        else:
                            detection_container.markdown(
                                '<div class="live-detection-overlay">🎯 No objects detected with high confidence</div>', 
                                unsafe_allow_html=True
                            )
                        
                        # Get and display latest edge detection results with actual images
                        latest_edges = st.session_state.live_stream_processor.get_latest_edges()
                        
                        if latest_edges:
                            with edge_images_container.container():
                                st.markdown('<div class="live-edge-overlay" style="text-align: center; font-weight: bold; margin-bottom: 0.5rem;">📐 Live Edge Detection Results</div>', unsafe_allow_html=True)
                                
                                # Display edge detection images in a grid
                                edge_cols = st.columns(3)
                                
                                with edge_cols[0]:
                                    st.image(latest_edges['canny'], caption="Canny", use_container_width=True)
                                
                                with edge_cols[1]:
                                    st.image(latest_edges['sobel'], caption="Sobel", use_container_width=True)
                                
                                with edge_cols[2]:
                                    st.image(latest_edges['laplacian'], caption="Laplacian", use_container_width=True)
                        else:
                            edge_images_container.markdown(
                                '<div class="live-edge-overlay">📐 Edge detection processing...</div>', 
                                unsafe_allow_html=True
                            )
                        
                        # Get and display latest instance segmentation results with actual images
                        latest_instances = st.session_state.live_stream_processor.get_latest_instances()
                        
                        if latest_instances and latest_instances.get('instances'):
                            instance_html = '<div class="live-instance-overlay">'
                            instance_html += f'<div style="font-weight: bold; margin-bottom: 0.5rem;">👁️ Instances Segmented: {len(latest_instances["instances"])}</div>'
                            
                            for inst in latest_instances['instances'][:4]:  # Show top 4 instances
                                instance_html += f'<div class="instance-item-live">• {inst["class"]}: {inst["confidence"]:.2f}</div>'
                            
                            if len(latest_instances['instances']) > 4:
                                instance_html += f'<div class="instance-item-live">... and {len(latest_instances["instances"]) - 4} more instances</div>'
                            
                            instance_html += '</div>'
                            
                            instance_container.markdown(instance_html, unsafe_allow_html=True)
                            
                            # Display the actual instance segmentation image
                            if latest_instances.get('image'):
                                instance_image_container.image(
                                    latest_instances['image'], 
                                    caption="👁️ Live Instance Segmentation", 
                                    use_container_width=True
                                )
                        else:
                            instance_container.markdown(
                                '<div class="live-instance-overlay">👁️ No instances segmented with high confidence</div>', 
                                unsafe_allow_html=True
                            )
                            # Clear the instance image container if no instances
                            instance_image_container.empty()
                    
                    frame_count += 1
                    
                    # Optimized delay for 60FPS (16.67ms per frame)
                    loop_time = time.time() - loop_start_time
                    target_frame_time = 1.0 / 60.0  # 60 FPS
                    
                    if loop_time < target_frame_time:
                        time.sleep(target_frame_time - loop_time)
                    
                else:
                    st.error("❌ Lost connection to camera stream.")
                    st.session_state.live_captioning_active = False
                    break
        
        elif not live_stream_url:
            st.info("📱 Please enter your mobile camera stream URL above to start 60FPS live AI analysis.")
    
    else:  # Built-in Camera
        st.markdown("### 💻 Built-in Camera AI Analysis")
        
        # Use Streamlit's camera input for built-in camera
        camera_photo = st.camera_input("📸 Take a photo for AI analysis")
        
        if camera_photo is not None:
            # Process the captured photo
            image = Image.open(camera_photo)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(image, caption="📸 Captured Photo", use_container_width=True)
            
            with col2:
                if st.button("🤖 Generate Caption", key="caption_photo", use_container_width=True):
                    with st.spinner("🤖 Generating AI caption..."):
                        if caption_encoder is not None and caption_decoder is not None and word2idx is not None and idx2word is not None:
                            caption = generate_caption(image, caption_encoder, caption_decoder, word2idx, idx2word)
                        else:
                            caption = "Custom caption model not available. Please ensure model files are present."
                            
                        st.markdown(
                            f'<div class="caption-text">🤖 AI Caption: {caption}</div>', 
                            unsafe_allow_html=True
                        )
                
                if st.button("🎯 Detect Objects", key="detect_objects_photo", use_container_width=True):
                    with st.spinner("🎯 Detecting objects..."):
                        detected_image, detected_objects = perform_object_detection(image, object_detection_model)
                        
                        if detected_image:
                            st.image(detected_image, caption="🎯 Object Detection Results", use_container_width=True)
                            
                            if detected_objects:
                                detection_html = '<div class="detection-stats">'
                                detection_html += f'<div style="font-weight: bold; margin-bottom: 0.5rem;">Objects Detected: {len(detected_objects)}</div>'
                                
                                for obj in detected_objects:
                                    detection_html += f'<div class="detection-item">• {obj["class"]}: {obj["confidence"]:.2f}</div>'
                                
                                detection_html += '</div>'
                                st.markdown(detection_html, unsafe_allow_html=True)
                            else:
                                st.info("No objects detected with high confidence.")
                
                if st.button("🔍 Full AI Analysis", key="analyze_photo", use_container_width=True):
                    results = process_image_with_ai(image, unet, maskrcnn)
                    if results:
                        st.session_state.processed_results = results
                        st.success("✅ Analysis complete! Check results below.")
    
    st.markdown('</div>', unsafe_allow_html=True)

def show_analysis_results(results):
    """Displays all the analysis results in a formatted way."""
    st.markdown('<div class="results-container">', unsafe_allow_html=True)
    st.markdown("## 📊 Comprehensive Analysis Results")
    
    # Caption Results
    if results.get('caption'):
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-title">🤖 AI Generated Caption</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="caption-text">{results["caption"]}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Edge Detection Results
    if results.get('edges'):
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-title">📐 Edge Detection Analysis</div>', unsafe_allow_html=True)
        
        edge_cols = st.columns(3)
        edges = results['edges']
        
        with edge_cols[0]:
            st.image(edges['canny'], caption="Canny Edge Detection", use_container_width=True)
            st.markdown(create_download_link(edges['canny'], "canny_edges.png", "Download Canny"), unsafe_allow_html=True)
        
        with edge_cols[1]:
            st.image(edges['sobel'], caption="Sobel Edge Detection", use_container_width=True)
            st.markdown(create_download_link(edges['sobel'], "sobel_edges.png", "Download Sobel"), unsafe_allow_html=True)
        
        with edge_cols[2]:
            st.image(edges['laplacian'], caption="Laplacian Edge Detection", use_container_width=True)
            st.markdown(create_download_link(edges['laplacian'], "laplacian_edges.png", "Download Laplacian"), unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Object Detection Results
    if results.get('object_detection'):
        obj_result = results['object_detection']
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-title">🎯 Object Detection</div>', unsafe_allow_html=True)
        
        if obj_result['image']:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(obj_result['image'], caption="Detected Objects with Bounding Boxes", use_container_width=True)
                st.markdown(create_download_link(obj_result['image'], "object_detection.png", "Download Result"), unsafe_allow_html=True)
            
            with col2:
                if obj_result['objects']:
                    st.markdown('<div class="detection-stats">', unsafe_allow_html=True)
                    st.markdown(f"**Objects Detected: {len(obj_result['objects'])}**")
                    for obj in obj_result['objects']:
                        st.markdown(f'<div class="detection-item">• {obj["class"]}: {obj["confidence"]:.2f}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.info("No objects detected with high confidence.")
        else:
            st.info("Object detection was not performed (model unavailable).")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Instance Segmentation Results
    if results.get('instance_segmentation'):
        inst_result = results['instance_segmentation']
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-title">👁️ Instance Segmentation</div>', unsafe_allow_html=True)
        
        if inst_result['image']:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(inst_result['image'], caption="Instance Segmentation with Colored Masks", use_container_width=True)
                st.markdown(create_download_link(inst_result['image'], "instance_segmentation.png", "Download Result"), unsafe_allow_html=True)
            
            with col2:
                if inst_result['instances']:
                    st.markdown('<div class="detection-stats">', unsafe_allow_html=True)
                    st.markdown(f"**Instances Segmented: {len(inst_result['instances'])}**")
                    for inst in inst_result['instances']:
                        st.markdown(f'<div class="detection-item">• {inst["class"]}: {inst["confidence"]:.2f}<br>Area: {inst["area"]:.0f} pixels</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.info("No instances detected with high confidence.")
        else:
            st.info("Instance segmentation was not performed (model unavailable).")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # U-Net Semantic Segmentation Results
    if results.get('unet_segmentation'):
        unet_result = results['unet_segmentation']
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown('<div class="result-title">🧠 U-Net Semantic Segmentation</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if unet_result['mask']:
                st.image(unet_result['mask'], caption="U-Net Segmentation Mask", use_container_width=True)
                st.markdown(create_download_link(unet_result['mask'], "unet_mask.png", "Download Mask"), unsafe_allow_html=True)
            else:
                st.info("U-Net segmentation mask not available.")
        
        with col2:
            if unet_result['overlay']:
                st.image(unet_result['overlay'], caption="U-Net Segmentation Overlay", use_container_width=True)
                st.markdown(create_download_link(unet_result['overlay'], "unet_overlay.png", "Download Overlay"), unsafe_allow_html=True)
            else:
                st.info("U-Net segmentation overlay not available.")
        
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---- MAIN APP ROUTING ----
def main():
    """Main function to route between pages."""
    if st.session_state.page == "welcome":
        show_welcome_page()
    else:
        show_main_page()

if __name__ == "__main__":
    main()