# Import Necessities
import os
import sys
import cv2
import time
import joblib
import random
import threading
import traceback
import numpy as np
import pillow_heif
from PIL import Image
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from flask import jsonify
from flask import Flask, render_template, Response, url_for, jsonify

# Initialize Flask App
app = Flask(__name__)

# Register the HEIF opener with Pillow
try:
    pillow_heif.register_heif_opener()
    print("✅ HEIF opener registered successfully.")
except Exception as e:
    print(f"⚠️ Warning: Could not register HEIF opener. HEIC files may not load. Error: {e}")

# ======= Configuration =======
# --- Face Detection ---
DETECTOR_TYPE = 'lbp'
HAAR_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml' 
LBP_CASCADE_PATH = 'C:/Users/user/OneDrive/Desktop/EE4228 Assignment 1/Model/lbpcascade_frontalface.xml' # UPDATE THIS IF NEEDED
DETECT_SCALE_FACTOR = 1.05 # The scaleFactor determines how much the image size is reduced at each scale.
DETECT_MIN_NEIGHBORS = 7 # The minNeighbors parameter sets how many neighboring rectangles (detections) are required to confirm an object (face).
DETECT_MIN_SIZE = (90, 90) # The minSize parameter defines the smallest possible face size to be considered for detection.

# Preprocessing
USE_CLAHE = False
# Recognition
RECOGNITION_THRESHOLD = 0.55
PCA_COMPONENTS = 80
LDA_COMPONENTS = 7
FACE_RESIZE_DIM = (90, 90)
# --- Paths ---
DATASET_PATH = "C:/Users/user/OneDrive/Desktop/EE4228 Assignment 1/Raw Data" # <--- UPDATE THIS IF NEEDED
MODEL_PATH = "C:/Users/user/OneDrive/Desktop/EE4228 Assignment 1/Model/face_recognition_model_v2.pkl" # <--- UPDATE THIS IF NEEDED

# --- Live Recognition ---
WEBCAM_INDEX = 1

# ======= Helper Function for Loading Images (including HEIC) =======
def load_image(img_path):
    try:
        lower_img_path = img_path.lower()
        if lower_img_path.endswith(('.heic', '.heif')): 
            try:
                heif_file_container = pillow_heif.read_heif(img_path)

                if not heif_file_container:
                    print(f"⚠️ HEIC/HEIF file is empty or invalid: {img_path}")
                    return None

                primary_image = heif_file_container[0]

                # Create a PIL Image object using attributes from the HeifImage object
                image_pil = Image.frombytes(
                    primary_image.mode,    
                    primary_image.size,    
                    primary_image.data,    
                    "raw",                 
                    primary_image.mode,    
                    primary_image.stride,  
                )

                # Convert PIL Image (which is usually RGB or RGBA) to OpenCV image (BGR)
                image_np = np.array(image_pil)
                if image_np.ndim == 3:
                    if image_np.shape[2] == 4: # RGBA
                        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
                    elif image_np.shape[2] == 3: # RGB
                        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                    else:
                        print(f"⚠️ Unexpected channel count ({image_np.shape[2]}) in HEIC: {img_path}")
                        return None
                elif image_np.ndim == 2: # Grayscale
                    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
                else:
                    print(f"⚠️ Unexpected numpy array dimensions ({image_np.ndim}) after HEIC conversion: {img_path}")
                    return None

                return image_bgr

            except IndexError:
                print(f"❌ Error: No images found within the HEIC/HEIF container: {img_path}")
                return None
            except pillow_heif.HeifError as heif_err:
                 print(f"❌ Pillow-Heif Error processing {img_path}: {heif_err}")
                 return None
            except Exception as heic_proc_err:
                print(f"❌ Unexpected Error during HEIC processing of {img_path}: {heic_proc_err}")
                return None
        else:
            # Load standard image formats using cv2.imread (loads as BGR)
            image = cv2.imread(img_path)
            if image is None:
                print(f"⚠️ Failed to load standard image (check path/format/permissions): {img_path}")
            return image
    except Exception as e:
        print(f"❌ Outer Error processing image path {img_path}: {e}")
        return None

# ======= Utility Functions =======
# preprocess_image_for_detection and augment_image
def preprocess_image_for_detection(img):
    if img is None:
        return None
    # Ensure image is 3-channel BGR before converting to Gray
    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 2:
        gray = img # grayscale
    else:
        print(f"⚠️ Unexpected image dimensions for preprocessing: {img.shape}")
        return None

    # Apply contrast enhancement
    if USE_CLAHE:
        # Create CLAHE object
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized = clahe.apply(gray)
    else:
        # Use global histogram equalization
        equalized = cv2.equalizeHist(gray)

    return equalized

def blur_image(image, kernel_size=(5, 5)):
    return cv2.GaussianBlur(image, kernel_size, 0)

def random_translation(image, max_shift=10):
    tx = np.random.randint(-max_shift, max_shift)
    ty = np.random.randint(-max_shift, max_shift)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]),
                                borderMode=cv2.BORDER_REFLECT_101)
    return translated

def random_scaling(image, scale_range=(0.9, 1.1)):
    # Randomly scales the image and then crops or pads to retain the original size.
    scale = np.random.uniform(scale_range[0], scale_range[1])
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = image.shape[:2]
    resized_h, resized_w = resized.shape[:2]

    # Vertical adjustment
    if resized_h > h:
        start_y = (resized_h - h) // 2
        resized = resized[start_y:start_y+h, :]
    else:
        pad_y = (h - resized_h) // 2
        resized = cv2.copyMakeBorder(resized, pad_y, h - resized_h - pad_y, 0, 0,
                                     cv2.BORDER_REFLECT_101)

    # Horizontal adjustment
    if resized_w > w:
        start_x = (resized_w - w) // 2
        resized = resized[:, start_x:start_x+w]
    else:
        pad_x = (w - resized_w) // 2
        resized = cv2.copyMakeBorder(resized, 0, 0, pad_x, w - resized_w - pad_x,
                                     cv2.BORDER_REFLECT_101)
    return resized

def adjust_brightness_contrast(image, brightness=30, contrast=30):
    # Adjusts brightness and contrast
    # new_img = alpha*img + beta,
    # alpha = (contrast+100)/100 and beta = brightness.
    alpha = (contrast + 100) / 100.0
    beta = brightness
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return adjusted

def add_gaussian_noise(image, mean=0, var=10):
    sigma = var ** 0.5
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy

def random_shear(image, shear_range=0.2):
    rows, cols = image.shape
    m = np.random.uniform(-shear_range, shear_range)
    M = np.array([[1, m, 0],
                  [0, 1, 0]], dtype=np.float32)
    sheared = cv2.warpAffine(image, M, (cols, rows),
                             borderMode=cv2.BORDER_REFLECT_101)
    return sheared

def gamma_correction(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(image, table)

def perspective_transform(image, max_warp=0.1):
    rows, cols = image.shape
    src_pts = np.float32([[0,0], [cols, 0], [0, rows], [cols, rows]])
    delta_w = cols * max_warp
    delta_h = rows * max_warp
    dst_pts = np.float32([
        [np.random.uniform(0, delta_w), np.random.uniform(0, delta_h)],
        [cols - np.random.uniform(0, delta_w), np.random.uniform(0, delta_h)],
        [np.random.uniform(0, delta_w), rows - np.random.uniform(0, delta_h)],
        [cols - np.random.uniform(0, delta_w), rows - np.random.uniform(0, delta_h)]
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (cols, rows), borderMode=cv2.BORDER_REFLECT_101)
    return warped

def vertical_flip(image):
    return cv2.flip(image, 0)

def random_erasing(image, sl=0.02, sh=0.2, r1=0.3):
    img_h, img_w = image.shape
    area = img_h * img_w

    target_area = np.random.uniform(sl, sh) * area
    aspect_ratio = np.random.uniform(r1, 1/r1)

    h_erase = int(round(np.sqrt(target_area * aspect_ratio)))
    w_erase = int(round(np.sqrt(target_area / aspect_ratio)))

    if h_erase < img_h and w_erase < img_w:
        x1 = np.random.randint(0, img_w - w_erase)
        y1 = np.random.randint(0, img_h - h_erase)
        erased = image.copy()
        # Fill the selected area with zero (black)
        erased[y1:y1+h_erase, x1:x1+w_erase] = 0
        return erased
    else:
        return image

def augment_image(image):
    # Applies advanced data augmentation techniques to a single face crop
    # Input should be a 2D grayscale image
    # Returns a list of augmented images (including the original)

    augmented_images = [image]  # Start with the original

    rows, cols = image.shape
    center = (cols / 2, rows / 2)

    # Original slight rotations (5° and -5°)
    for angle in [5, -5]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (cols, rows),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        augmented_images.append(rotated)
    
    # Additional rotations (10° and -10°)
    for angle in [10, -10]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (cols, rows),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        augmented_images.append(rotated)

    # Horizontal Flip
    flipped_h = cv2.flip(image, 1)
    augmented_images.append(flipped_h)
    
    # Vertical Flip
    flipped_v = vertical_flip(image)
    augmented_images.append(flipped_v)

    # Blurring
    blurred = blur_image(image, kernel_size=(5, 5))
    augmented_images.append(blurred)

    # Random Translation
    translated = random_translation(image, max_shift=10)
    augmented_images.append(translated)

    # Random Scaling
    scaled = random_scaling(image, scale_range=(0.9, 1.1))
    augmented_images.append(scaled)

    # Brightness & Contrast Adjustment
    brightness_contrast = adjust_brightness_contrast(image, brightness=30, contrast=30)
    augmented_images.append(brightness_contrast)

    # Gaussian Noise
    noisy = add_gaussian_noise(image, mean=0, var=10)
    augmented_images.append(noisy)

    # Random Shearing
    sheared = random_shear(image, shear_range=0.2)
    augmented_images.append(sheared)
    
    # Gamma Correction Variation (simulate different lighting)
    gamma_corrected = gamma_correction(image, gamma=np.random.uniform(0.5, 1.5))
    augmented_images.append(gamma_corrected)
    
    # Perspective Transformation (simulate angle change)
    perspective_changed = perspective_transform(image, max_warp=0.1)
    augmented_images.append(perspective_changed)
    
    # Random Erasing (simulate occlusions)
    erased = random_erasing(image)
    augmented_images.append(erased)

    return augmented_images
    # In summary, 13 Augmentation Techniques in Total:
    # Original Slight Rotations, Additional Rotations, Horizontal Flip, 
    # Vertical Flip, Blurring, Random Translation, Random Scaling, 
    # Brightness & Contrast Adjustment, Gaussian Noise, Random Shearing, 
    # Gamma Correction Variation, Perspective Transformation, Random Erasing

# ======= Model Training Function =======
# Modified log_message so it requires the shared_state parameter.
def log_message(shared_state, message):
    print(message)
    shared_state["training_logs"] += message + "\n"

def train_model(dataset_path, model_save_path, detector_type, shared_state):
    log_message(shared_state, f"🔍 Training Face Recognition Model (Detector: {detector_type.upper()}, Method: PCA + LDA + Optimized & Calibrated SVM)...")
    shared_state["training_progress"] = 2

    # --- Select and Load Cascade Classifier ---
    if detector_type == 'lbp':
        cascade_path = LBP_CASCADE_PATH
    elif detector_type == 'haar':
        cascade_path = HAAR_CASCADE_PATH
    else:
        log_message(shared_state, f"❌ Error: Invalid detector_type '{detector_type}'. Choose 'haar' or 'lbp'.")
        return

    log_message(shared_state, f"  Using cascade file: {cascade_path}")
    shared_state["training_progress"] = 5
    if not os.path.exists(cascade_path):
        log_message(shared_state, f"❌ FATAL ERROR: Cascade file not found at '{cascade_path}'")
        return
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        log_message(shared_state, f"❌ FATAL ERROR: Failed to load cascade classifier from '{cascade_path}'. Check file integrity and OpenCV installation.")
        return
    log_message(shared_state, "  Cascade classifier loaded successfully.")
    shared_state["training_progress"] = 8

    images_data, labels = [], []
    total_images_processed = 0
    total_faces_detected = 0
    total_augmented_samples = 0
    person_count = 0

    # --- Load and Process Dataset ---
    log_message(shared_state, f"⏳ Loading dataset from: " + dataset_path)
    shared_state["training_progress"] = 12
    if not os.path.isdir(dataset_path):
        log_message(shared_state, f"❌ Error: Dataset path not found or is not a directory: {dataset_path}")
        return

    # Iterate through person folders
    for person_name in sorted(os.listdir(dataset_path)):  # Sort for consistent order
        person_dir = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_dir) or person_name.startswith('.'):
            continue

        person_count += 1
        log_message(shared_state, f"\n  Processing person {person_count}: {person_name}")
        person_img_count = 0
        person_face_count = 0
        person_augmented_count = 0

        # Iterate through images in the person's folder
        for img_filename in sorted(os.listdir(person_dir)):  # Sort for consistent order
            if img_filename.startswith('.'):
                continue

            img_path = os.path.join(person_dir, img_filename)
            img_bgr = load_image(img_path)
            total_images_processed += 1
            person_img_count += 1

            if img_bgr is None:
                continue

            # Preprocess for detection (Grayscale + CLAHE/Equalize)
            img_processed_for_detection = preprocess_image_for_detection(img_bgr)
            if img_processed_for_detection is None:
                continue

            # Detect faces using the chosen cascade and parameters
            faces = face_cascade.detectMultiScale(
                img_processed_for_detection,
                scaleFactor=DETECT_SCALE_FACTOR,
                minNeighbors=DETECT_MIN_NEIGHBORS,
                minSize=DETECT_MIN_SIZE
            )

            if len(faces) == 0:
                continue

            # If multiple faces are detected, use the first one
            (x, y, w, h) = faces[0]
            total_faces_detected += 1
            person_face_count += 1

            # Crop the face from the processed grayscale image
            face_crop = img_processed_for_detection[y:y+h, x:x+w]

            # Resize the cropped face to the standard dimension
            face_resized = cv2.resize(face_crop, FACE_RESIZE_DIM, interpolation=cv2.INTER_LINEAR)

            # Apply data augmentation
            augmented_faces = augment_image(face_resized)
            num_augmented = len(augmented_faces)
            person_augmented_count += num_augmented

            for aug_face in augmented_faces:
                # Flatten the face image and append with the label (person_name)
                images_data.append(aug_face.flatten())
                labels.append(person_name)

        shared_state["training_progress"] += 1
        log_message(shared_state, f"    Processed {person_img_count} images.")
        shared_state["training_progress"] += 2
        log_message(shared_state, f"    Detected faces in {person_face_count} images.")
        shared_state["training_progress"] += 2
        log_message(shared_state, f"    Generated {person_augmented_count} augmented samples for {person_name}.")
        shared_state["training_progress"] += 1

    total_augmented_samples = len(images_data)

    if not images_data:
        log_message(shared_state, "\n❌ FATAL ERROR: No faces were successfully detected and processed in the entire dataset.")
        return

    log_message(shared_state, f"\n✅ Dataset loading summary:")
    log_message(shared_state, f"  - Total augmented samples generated: {total_augmented_samples}")
    log_message(shared_state, f"  - Number of individuals (classes): {person_count}")
    shared_state["training_progress"] = 60

    # --- Feature Extraction and Training ---
    log_message(shared_state, "\n⏳ Preparing data for training...")
    images_data = np.array(images_data, dtype=np.float32)
    labels = np.array(labels)
    shared_state["training_progress"] = 65

    # Encode labels numerically
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    log_message(shared_state, f"  - Encoded labels for {num_classes} classes: {', '.join(label_encoder.classes_)}")

    # 1. PCA
    shared_state["training_progress"] = 70
    n_samples = images_data.shape[0]
    n_features = images_data.shape[1]
    pca_n_components = min(n_samples, n_features, PCA_COMPONENTS)
    if pca_n_components <= 0:
        log_message(shared_state, "❌ Error: Not enough samples or features for PCA.")
        return
    log_message(shared_state, f"  - Applying PCA (reducing to {pca_n_components} components)...")
    pca = PCA(n_components=pca_n_components, whiten=True, svd_solver='randomized', random_state=42)
    images_pca = pca.fit_transform(images_data)
    log_message(shared_state, f"    - PCA complete. Explained variance ratio: {np.sum(pca.explained_variance_ratio_):.4f}")
    shared_state["training_progress"] = 75

    # 2. LDA
    if num_classes < 2:
        log_message(shared_state, "❌ Error: Need at least two classes for LDA.")
        images_features = images_pca
        lda = None
    else:
        lda_n_components = max(1, min(num_classes - 1, pca_n_components, LDA_COMPONENTS))
        log_message(shared_state, f"  - Applying LDA (reducing to {lda_n_components} components)...")
        lda = LDA(n_components=lda_n_components, solver='svd')
        try:
            images_features = lda.fit_transform(images_pca, labels_encoded)
            log_message(shared_state, "    - LDA complete.")
        except Exception as e:
            log_message(shared_state, f"❌ Error during LDA: {e}.")
            images_features = images_pca

    log_message(shared_state, f"  - Final feature vector size per sample: {images_features.shape[1]}")
    shared_state["training_progress"] = 80

    # 3. SVM Classification
    log_message(shared_state, "  - Training SVM classifier with GridSearchCV...")
    param_grid = {
        'C': [1, 10, 50, 100],
        'gamma': [0.001, 0.01, 0.1, 'scale'],
        'kernel': ['rbf']
    }
    shared_state["training_progress"] = 85
    base_svc = SVC(probability=False, class_weight='balanced', random_state=42)
    grid_search = GridSearchCV(base_svc, param_grid, cv=3, n_jobs=-1, verbose=1)
    grid_search.fit(images_features, labels_encoded)
    log_message(shared_state, f"    - Best SVM parameters found: {grid_search.best_params_}")
    log_message(shared_state, f"    - Best cross-validation score: {grid_search.best_score_:.4f}")
    best_base_estimator = grid_search.best_estimator_
    shared_state["training_progress"] = 90

    # Calibrate
    log_message(shared_state, "  - Calibrating the best SVM model...")
    calibrated_clf = CalibratedClassifierCV(estimator=best_base_estimator, cv=3, method='sigmoid')
    calibrated_clf.fit(images_features, labels_encoded)
    shared_state["training_progress"] = 95
    log_message(shared_state, "    - Calibration complete.")
    shared_state["training_progress"] = 100

    # --- Save the Model Components ---
    log_message(shared_state, f"\n💾 Saving trained model components to: {model_save_path}")
    try:
        model_data = {
            'pca': pca, 'lda': lda, 'label_encoder': label_encoder,
            'classifier': calibrated_clf, 'face_resize_dim': FACE_RESIZE_DIM,
            'detector_type': detector_type, 'use_clahe': USE_CLAHE,
            'classes': list(label_encoder.classes_)
        }
        joblib.dump(model_data, model_save_path)
        log_message(shared_state, f"✅ Model training complete and saved successfully to '{model_save_path}'.")
    except Exception as e:
        log_message(shared_state, f"❌ Error saving model: {e}")

funny_sentences = [
    "Welcome boss 😎",
    "You are so handsome today! 💖",
    "Have a nice day! ☀️",
    "What's cookin, good lookin? 🕶️",
    "Your fans are waiting 📸",
    "Ready to conquer the world 🌍"
]

# ======= Helper Function to Recognize a Single Face =======
def recognize_single_face(face_crop_gray, model_data, threshold=RECOGNITION_THRESHOLD):
    """
    Recognizes a single pre-processed (grayscale) face crop.
    """
    pca = model_data.get('pca')
    lda = model_data.get('lda') 
    label_encoder = model_data.get('label_encoder')
    clf = model_data.get('classifier')
    target_dim = model_data.get('face_resize_dim', (104, 104))

    if pca is None or label_encoder is None or clf is None:
        print("❌ Error: Model data is missing essential components.")
        return "Error", 0.0, (0, 0, 255)
    if face_crop_gray is None or face_crop_gray.size == 0:
        return "Error", 0.0, (0, 0, 255)

    try:
        face_resized = cv2.resize(face_crop_gray, target_dim, interpolation=cv2.INTER_LINEAR)
        face_flattened = face_resized.flatten().reshape(1, -1)
        face_pca = pca.transform(face_flattened)

        if lda is not None:
            face_features = lda.transform(face_pca)
        else:
            face_features = face_pca

        pred_probs = clf.predict_proba(face_features)
        pred_label_index = np.argmax(pred_probs)
        confidence = pred_probs[0][pred_label_index]

        if confidence >= threshold:
            name = label_encoder.inverse_transform([pred_label_index])[0]
            color = (0, 255, 0) # Green
            return name, confidence, color
        else:
            return "Unknown", confidence, (0, 0, 255) # Red

    except Exception as e:
        print(f"❌ Error during face recognition step: {e}")
        return "Error", 0.0, (0, 0, 255)

# ======= Real-Time Face Recognition (Live Webcam) =======
def recognize_faces_live(model_load_path=MODEL_PATH, webcam_idx=WEBCAM_INDEX):
    """
    Performs real-time face recognition using the specified webcam.
    This function also streams the webcam feed as MJPEG.
    """
    print("\n🔍 Loading Face Recognition Model for Live Recognition...")
    try:
        model_data = joblib.load(model_load_path)
        if not all(k in model_data for k in ['pca', 'label_encoder', 'classifier', 'face_resize_dim']):
             raise ValueError("Model file is missing essential components.")

        trained_detector_type = model_data.get('detector_type', 'haar')
        trained_use_clahe = model_data.get('use_clahe', False)
        known_classes = model_data.get('classes', ['N/A'])

        print(f"  Model Details:")
        print(f"   - Trained Detector: {trained_detector_type.upper()}")
        print(f"   - Trained with CLAHE: {trained_use_clahe}")
        print(f"   - Face Resize Dim: {model_data['face_resize_dim']}")
        print(f"   - Known Classes: {', '.join(known_classes)}")

    except FileNotFoundError:
        print(f"❌ FATAL ERROR: Model file not found at '{model_load_path}'!")
        return
    except Exception as e:
        print(f"❌ FATAL ERROR: Failed to load or validate model file '{model_load_path}'. Error: {e}")
        return

    # --- Initialize Face Detector ---
    if trained_detector_type == 'lbp':
        cascade_path = LBP_CASCADE_PATH
    else:
        cascade_path = HAAR_CASCADE_PATH

    print(f"  Using cascade file for live detection: {cascade_path}")
    if not os.path.exists(cascade_path):
        print(f"❌ FATAL ERROR: Cascade file not found at '{cascade_path}' for live detection.")
        return
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"❌ FATAL ERROR: Failed to load cascade classifier from '{cascade_path}' for live detection.")
        return
    print("✅ Model and Detector loaded successfully.")

    # --- Initialize Video Capture ---
    print(f"\n🚀 Attempting to open webcam index: {webcam_idx}")
    cap = cv2.VideoCapture(webcam_idx)

    if not cap.isOpened():
        print(f"⚠️ Warning: Could not open webcam index {webcam_idx}.")
        fallback_idx = 1 if webcam_idx == 0 else 0
        print(f"   Attempting fallback webcam index: {fallback_idx}")
        cap = cv2.VideoCapture(fallback_idx)
        if not cap.isOpened():
            print(f"❌ FATAL ERROR: Could not open any webcam at index {webcam_idx} or {fallback_idx}.")
            return
        else:
             print(f"✅ Successfully opened camera at index {fallback_idx}.")
    else:
        print(f"✅ Successfully opened camera at index {webcam_idx}.")

    print("\n🟢 Starting Live Face Recognition...")

    frame_count = 0
    start_time_fps = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Failed to capture frame from webcam.")
            time.sleep(0.5)
            break

        # Preprocessing for Detection
        processed_frame_for_detection = preprocess_image_for_detection(frame)
        if processed_frame_for_detection is None:
            cv2.imshow('Live Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            continue

        # Face Detection
        detect_start_time = time.time()
        faces = face_cascade.detectMultiScale(
            processed_frame_for_detection,
            scaleFactor=DETECT_SCALE_FACTOR,
            minNeighbors=DETECT_MIN_NEIGHBORS,
            minSize=DETECT_MIN_SIZE
        )
        detect_time = time.time() - detect_start_time

        recognition_time_total = 0
        # Process Each Detected Face
        for (x, y, w, h) in faces:
            face_crop_gray = processed_frame_for_detection[y:y+h, x:x+w]

            recog_start_time = time.time()
            name, confidence, color = recognize_single_face(face_crop_gray, model_data, threshold=RECOGNITION_THRESHOLD)
            recog_time = time.time() - recog_start_time
            recognition_time_total += recog_time

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f"{name} ({confidence:.2f}): {random.choice(funny_sentences)}"
            text_y = y - 10 if y - 10 > 10 else y + 10
            cv2.putText(frame, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Display FPS
        frame_count += 1
        elapsed_time = time.time() - start_time_fps
        if elapsed_time > 1.0:  
            fps = frame_count / elapsed_time
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            frame_count = 0
            start_time_fps = time.time()

        # Encode the frame to JPEG
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        # Yield the frame as MJPEG stream
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

    # Release Resources
    print("🔌 Releasing camera and closing windows...")
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Live face recognition terminated cleanly.")

# ======= Routes =======
@app.route('/progress')
def progress():
    return jsonify({'progress': app.config["shared_state"].get("training_progress", 0)})

@app.route('/logs')
def logs():
    return jsonify({'logs': app.config["shared_state"].get("training_logs", "")})

# Modified /train route to pass the shared_state
@app.route('/train')
def train():
    if not os.path.isdir(DATASET_PATH):
        return "Dataset path not found. Please update the path and try again."
    shared_state["training_progress"] = 0  # Reset progress
    shared_state["training_logs"] = ""     # Clear logs
    from multiprocessing import Process
    proc = Process(target=train_model, args=(DATASET_PATH, MODEL_PATH, DETECTOR_TYPE, shared_state))
    proc.start()
    return render_template('training.html')

@app.route('/')
def menu():
    return render_template('menu.html')

@app.route('/live')
def live():
    return render_template('live.html')

@app.route('/video_feed')
def video_feed():
    return Response(recognize_faces_live(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ======= Main =======
# --- Main block with Waitress ---
if __name__ == "__main__":
    # Waitress wraps around Flask to provide more efficient request handling, potentially reducing lag
    from waitress import serve
    import webbrowser
    import threading
    import time
    from multiprocessing import Manager

    manager = Manager()
    shared_state = manager.dict()
    shared_state["training_progress"] = 0
    shared_state["training_logs"] = ""
    app.config["shared_state"] = shared_state 

    def open_browser():
        time.sleep(1)
        webbrowser.open_new("http://127.0.0.1:5002/")

    threading.Thread(target=open_browser).start()
    serve(app, host="0.0.0.0", port=5002)