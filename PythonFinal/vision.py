"""
vision.py
Age estimation module.
"""

import cv2
import os
import glob
import torch
import numpy as np
import csv
import json
from datetime import datetime
from collections import Counter
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from deepface import DeepFace

DEFAULT_TEST_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\Photos\test\test_test"
DEEPFACE_DETECTOR = "retinaface"
CLASS_LABELS = ["Child (0-12)", "Teenager (13-20)", "Adult (21-44)",
                "Middle Age (45-64)", "Aged (65+)"]

print("Loading model...")
hf_processor = AutoImageProcessor.from_pretrained("prithivMLmods/MetaCLIP-2-Age-Range-Estimator")
hf_model = AutoModelForImageClassification.from_pretrained("prithivMLmods/MetaCLIP-2-Age-Range-Estimator")
print("Ready.\n")


def ensemble_predict(image_np):
    # HF prediction
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    inputs = hf_processor(images=Image.fromarray(image_rgb), return_tensors="pt")
    with torch.no_grad():
        hf_probs = torch.nn.functional.softmax(hf_model(**inputs).logits, dim=1).squeeze().numpy()
    
    # DeepFace prediction
    try:
        df_result = DeepFace.analyze(image_np, actions=["age"], 
                                      detector_backend=DEEPFACE_DETECTOR,
                                      enforce_detection=False)
        age = df_result[0]['age'] if isinstance(df_result, list) else df_result['age']
        centers = [6, 16.5, 32.5, 54.5, 75]
        weights = np.exp(-0.5 * ((np.array(centers) - age) / 5.0) ** 2)
        df_probs = weights / weights.sum()
    except:
        df_probs = np.ones(5) / 5
    
    # Ensemble
    ensemble_probs = (hf_probs + df_probs) / 2
    pred_idx = np.argmax(ensemble_probs)
    pred_label = CLASS_LABELS[pred_idx]
    child_adult = "Child" if pred_label in ["Child (0-12)", "Teenager (13-20)"] else "Adult"
    
    return pred_label, child_adult, float(ensemble_probs[pred_idx])


def run_with_id(user_id, output_dir):
    """Run vision analysis, return structured data. Saves live captured photos to an 'images' subfolder."""
    results_file = os.path.join(output_dir, f"user_{user_id}_vision.csv")
    predictions = []
    
    # Prepare directory for saving photos
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    print("1. Live capture\n2. Batch\n3. Skip")
    choice = input("Choice: ").strip()
    
    mode = "skipped"
    count = 0
    
    if choice == "1":
        mode = "live"
        cap = cv2.VideoCapture(0)
        for i in range(3):
            input(f"Enter for photo {i+1}...")
            ret, frame = cap.read()
            if ret:
                # Save the captured photo with a unique name
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                photo_filename = f"user_{user_id}_{timestamp}_photo_{i+1}.jpg"
                photo_path = os.path.join(images_dir, photo_filename)
                cv2.imwrite(photo_path, frame)
                print(f"Saved photo to {photo_path}")
                
                # Perform prediction
                label, ca, conf = ensemble_predict(frame)
                predictions.append({"label": label, "child_adult": ca, "conf": conf})
                print(f"  {label} ({ca})")
                count += 1
        cap.release()
    
    elif choice == "2":
        mode = "batch"
        folder = input(f"Folder (Enter={DEFAULT_TEST_DIR}): ").strip() or DEFAULT_TEST_DIR
        files = glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png"))
        for f in files[:5]:
            img = cv2.imread(f)
            if img is not None:
                label, ca, conf = ensemble_predict(img)
                predictions.append({"label": label, "child_adult": ca, "conf": conf})
                count += 1
    
    # Aggregate
    if predictions:
        labels = [p["label"] for p in predictions]
        dominant = Counter(labels).most_common(1)[0][0]
        ca_flag = "Child" if "Child" in dominant or "Teenager" in dominant else "Adult"
        avg_conf = round(np.mean([p["conf"] for p in predictions]), 3)
    else:
        dominant, ca_flag, avg_conf = None, None, 0.0
    
    # Save detail CSV
    with open(results_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["label", "child_adult", "confidence"])
        for p in predictions:
            writer.writerow([p["label"], p["child_adult"], p["conf"]])
    
    return {
        "mode": mode,
        "sample_count": count,
        "dominant_class": dominant,
        "child_adult_flag": ca_flag,
        "avg_confidence": avg_conf,
        "output_file": results_file
    }


if __name__ == "__main__":
    run_with_id("test", r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results")