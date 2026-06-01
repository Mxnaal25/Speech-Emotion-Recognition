import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, GRU, Dense, Dropout,
    Bidirectional, Conv1D, MaxPooling1D, Flatten, concatenate
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')
MLEND_PATH = os.path.join(SCRIPT_DIR, "MLEND")
# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================
# CONFIGURATION
# ============================================
# Fix: Get the correct path - the script's current directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Try multiple possible paths
possible_paths = [
    os.path.join(SCRIPT_DIR, "TESS Toronto emotional speech set data"),
    os.path.join(SCRIPT_DIR, "TESS Toronto emotional speech set data", "TESS Toronto emotional speech set data"),
    os.path.join(SCRIPT_DIR, "TESS_Toronto_emotional_speech_set"),
    os.path.join(SCRIPT_DIR, "tess"),
]

DATA_PATH = None
for path in possible_paths:
    if os.path.exists(path):
        DATA_PATH = path
        print(f"Found TESS dataset at: {DATA_PATH}")
        break

# If still not found, search for any folder containing TESS
if DATA_PATH is None:
    for item in os.listdir(SCRIPT_DIR):
        item_path = os.path.join(SCRIPT_DIR, item)
        if "TESS" in item and os.path.isdir(item_path):
            DATA_PATH = item_path
            print(f"Found TESS dataset at: {DATA_PATH}")
            break
        # Check inside the folder
        if os.path.isdir(item_path):
            for subitem in os.listdir(item_path):
                if "TESS" in subitem:
                    subitem_path = os.path.join(item_path, subitem)
                    if os.path.isdir(subitem_path):
                        DATA_PATH = subitem_path
                        print(f"Found TESS dataset at: {DATA_PATH}")
                        break
            if DATA_PATH:
                break

if DATA_PATH is None:
    print("ERROR: Could not find TESS dataset!")
    print(f"Current script directory: {SCRIPT_DIR}")
    print("Contents of current directory:")
    for item in os.listdir(SCRIPT_DIR):
        print(f"  - {item}")
    sys.exit(1)

AUGMENT = True
NOISE_FACTOR = 0.005  # Background noise intensity
SAMPLE_RATE = 22050
DURATION = 3  # seconds (most TESS files are ~2-3 seconds)
N_MFCC = 40
N_MELS = 128
MAX_PAD_LEN = 174  # For variable length audio

print(f"Using data path: {DATA_PATH}")
print(f"Path exists: {os.path.exists(DATA_PATH)}")

# ============================================
# DATA AUGMENTATION FUNCTIONS
# ============================================
def add_background_noise(audio, noise_factor=NOISE_FACTOR):
    """Add random background noise"""
    noise = np.random.randn(len(audio))
    augmented = audio + noise_factor * noise
    return augmented

def shift_audio(audio, shift_max=0.3):
    """Time shift audio"""
    shift = int(len(audio) * shift_max * np.random.uniform())
    if shift > 0:
        augmented = np.roll(audio, shift)
        augmented[:shift] = 0
    else:
        augmented = audio
    return augmented

def change_pitch(audio, sr, n_steps=2):
    """Change pitch slightly"""
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

def change_speed(audio, speed_factor=0.9):
    """Change speed slightly"""
    return librosa.effects.time_stretch(audio, rate=speed_factor)

def augment_audio(audio, sr):
    """Apply random augmentation to audio"""
    augmentation_type = np.random.choice(['noise', 'shift', 'pitch', 'speed', 'none'])
    
    if augmentation_type == 'noise':
        return add_background_noise(audio)
    elif augmentation_type == 'shift':
        return shift_audio(audio)
    elif augmentation_type == 'pitch' and len(audio) > 0:
        return change_pitch(audio, sr)
    elif augmentation_type == 'speed':
        return change_speed(audio)
    else:
        return audio

# ============================================
# FEATURE EXTRACTION
# ============================================
def extract_features(file_path, augment=False, sr=SAMPLE_RATE):
    """Extract MFCC and Mel-spectrogram features"""
    try:
        # Load audio
        audio, sr = librosa.load(file_path, sr=sr, duration=DURATION, mono=True)
        
        # Pad or truncate to fixed length
        if len(audio) < sr * DURATION:
            audio = np.pad(audio, (0, sr * DURATION - len(audio)))
        else:
            audio = audio[:sr * DURATION]
        
        # Apply augmentation
        if augment:
            audio = augment_audio(audio, sr)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        
        # Extract Mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Pad or truncate to fixed length
        if mfcc.shape[1] < MAX_PAD_LEN:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_PAD_LEN - mfcc.shape[1])))
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, MAX_PAD_LEN - mel_spec_db.shape[1])))
        else:
            mfcc = mfcc[:, :MAX_PAD_LEN]
            mel_spec_db = mel_spec_db[:, :MAX_PAD_LEN]
        
        return mfcc.T, mel_spec_db.T  # Return transposed for time steps
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None, None

# ============================================
# LOAD AND PROCESS DATASET
# ============================================
def load_dataset(data_path, augment_data=False):
    """Load TESS dataset and extract features"""
    emotions = []
    mfcc_features = []
    mel_features = []
    
    # Check if path exists
    if not os.path.exists(data_path):
        print(f"Error: Path '{data_path}' does not exist!")
        return np.array([]), np.array([]), np.array([])
    
    # Get all emotion folders
    emotion_folders = [f for f in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, f))]
    
    print(f"Found {len(emotion_folders)} emotion folders")
    print("Folders found:", emotion_folders)
    
    # If no folders found, check if there's a subdirectory
    if len(emotion_folders) == 0:
        # Look for subdirectories that might contain the emotion folders
        for item in os.listdir(data_path):
            item_path = os.path.join(data_path, item)
            if os.path.isdir(item_path):
                sub_folders = [f for f in os.listdir(item_path) if os.path.isdir(os.path.join(item_path, f))]
                if len(sub_folders) > 0:
                    print(f"Found subdirectory '{item}' with {len(sub_folders)} folders")
                    data_path = item_path
                    emotion_folders = sub_folders
                    break
    
    # Map folder names to emotions
    emotion_map = {}
    for folder in emotion_folders:
        folder_lower = folder.lower()
        if 'angry' in folder_lower:
            emotion = 'angry'
        elif 'disgust' in folder_lower:
            emotion = 'disgust'
        elif 'fear' in folder_lower:
            emotion = 'fear'
        elif 'happy' in folder_lower:
            emotion = 'happy'
        elif 'pleasant_surprise' in folder_lower or 'pleasant_surprised' in folder_lower:
            emotion = 'pleasant_surprise'
        elif 'sad' in folder_lower:
            emotion = 'sad'
        elif 'neutral' in folder_lower:
            emotion = 'neutral'
        else:
            continue
        emotion_map[folder] = emotion
    
    print(f"Identified {len(emotion_map)} emotion folders")
    
    for folder, emotion in emotion_map.items():
        folder_path = os.path.join(data_path, folder)
        audio_files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
        
        print(f"Processing {emotion} from folder {folder}: {len(audio_files)} files")
        
        for audio_file in audio_files:
            file_path = os.path.join(folder_path, audio_file)
            
            # Extract features without augmentation for original data
            mfcc, mel = extract_features(file_path, augment=False)
            if mfcc is not None:
                mfcc_features.append(mfcc)
                mel_features.append(mel)
                emotions.append(emotion)
            
            # Extract features with augmentation for augmented data
            if augment_data:
                mfcc_aug, mel_aug = extract_features(file_path, augment=True)
                if mfcc_aug is not None:
                    mfcc_features.append(mfcc_aug)
                    mel_features.append(mel_aug)
                    emotions.append(emotion)
    
    if len(mfcc_features) == 0:
        print("ERROR: No features extracted! Check your dataset path and files.")
        return np.array([]), np.array([]), np.array([])
    
    return np.array(mfcc_features), np.array(mel_features), np.array(emotions)

    # ── ADD THIS after the TESS emotion_map loop ──────────────────
def load_mlend_dataset(mlend_path, augment_data=False):
    """Load MLEND dataset (bored, excited, neutral, question)"""
    mfcc_features = []
    mel_features = []
    emotions = []

    MLEND_EMOTIONS = ['bored', 'excited', 'neutral', 'question']

    for emotion in MLEND_EMOTIONS:
        folder_path = os.path.join(mlend_path, emotion)
        if not os.path.exists(folder_path):
            print(f"Warning: MLEND folder not found: {folder_path}")
            continue

        audio_files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
        print(f"MLEND - {emotion}: {len(audio_files)} files")

        for audio_file in audio_files:
            file_path = os.path.join(folder_path, audio_file)
            mfcc, mel = extract_features(file_path, augment=False)
            if mfcc is not None:
                mfcc_features.append(mfcc)
                mel_features.append(mel)
                emotions.append(emotion)

            if augment_data:
                mfcc_aug, mel_aug = extract_features(file_path, augment=True)
                if mfcc_aug is not None:
                    mfcc_features.append(mfcc_aug)
                    mel_features.append(mel_aug)
                    emotions.append(emotion)

    return np.array(mfcc_features), np.array(mel_features), np.array(emotions)
# ============================================
# BUILD DUAL INPUT MODEL
# ============================================
def build_dual_model(input_shape_mfcc, input_shape_mel, num_classes):
    """Build model with dual inputs (MFCC and Mel-spectrogram)"""
    
    # Input branch 1: MFCC
    input_mfcc = Input(shape=input_shape_mfcc, name='mfcc_input')
    x1 = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(input_mfcc)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x1)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = Bidirectional(GRU(64, return_sequences=True))(x1)
    x1 = Bidirectional(GRU(32))(x1)
    x1 = Dropout(0.5)(x1)
    
    # Input branch 2: Mel-spectrogram
    input_mel = Input(shape=input_shape_mel, name='mel_input')
    x2 = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(input_mel)
    x2 = MaxPooling1D(pool_size=2)(x2)
    x2 = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x2)
    x2 = MaxPooling1D(pool_size=2)(x2)
    x2 = Bidirectional(GRU(64, return_sequences=True))(x2)
    x2 = Bidirectional(GRU(32))(x2)
    x2 = Dropout(0.5)(x2)
    
    # Concatenate both branches
    concatenated = concatenate([x1, x2])
    
    # Dense layers
    dense1 = Dense(128, activation='relu')(concatenated)
    dropout1 = Dropout(0.5)(dense1)
    dense2 = Dense(64, activation='relu')(dropout1)
    
    # Output layer for emotion classification
    emotion_output = Dense(num_classes, activation='softmax', name='emotion_output')(dense2)
    
    # Create model
    model = Model(inputs=[input_mfcc, input_mel], outputs=emotion_output)
    
    return model

# ============================================
# ATTENTION LAYER (for compatibility)
# ============================================
class AttentionLayer(layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', 
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal', 
                                 trainable=True)
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        score = tf.nn.tanh(tf.matmul(x, self.W))
        weights = tf.nn.softmax(score, axis=1)
        weighted_sum = tf.reduce_sum(x * weights, axis=1)
        return weighted_sum
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        return config

# ============================================
# MAIN TRAINING PIPELINE
# ============================================
def main():
    print("="*50)
    print("TESS Speech Emotion Recognition Training")
    print("="*50)
    
    # Load and process dataset
    print("\n1. Loading dataset with augmentation...")
    # Load TESS
    mfcc_tess, mel_tess, labels_tess = load_dataset(DATA_PATH, augment_data=AUGMENT)

    # Load MLEND
    MLEND_PATH = os.path.join(SCRIPT_DIR, "MLEND")  # adjust if needed
    mfcc_mlend, mel_mlend, labels_mlend = load_mlend_dataset(MLEND_PATH, augment_data=AUGMENT)

    # Combine
    mfcc_data = np.concatenate([mfcc_tess, mfcc_mlend], axis=0)
    mel_data  = np.concatenate([mel_tess,  mel_mlend],  axis=0)
    emotion_labels = np.concatenate([labels_tess, labels_mlend], axis=0)

    print(f"\nCombined dataset: {len(emotion_labels)} samples")
    print(f"All emotions: {np.unique(emotion_labels)}")
    
    if len(mfcc_data) == 0:
        print("ERROR: Failed to load dataset. Please check the data path.")
        return
    
    print(f"\nDataset shape:")
    print(f"MFCC features: {mfcc_data.shape}")
    print(f"Mel features: {mel_data.shape}")
    print(f"Labels: {len(emotion_labels)}")
    
    # Encode labels
    print("\n2. Encoding labels...")
    le = LabelEncoder()
    encoded_labels = le.fit_transform(emotion_labels)
    categorical_labels = to_categorical(encoded_labels)
    
    print(f"Emotions found: {le.classes_.tolist()}")
    print(f"Number of classes: {len(le.classes_)}")
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Save label encoder
    import pickle
    with open('model/labels.pkl', 'wb') as f:
        pickle.dump(le.classes_, f)
    print("Saved label encoder to 'model/labels.pkl'")
    
    # Split data
    print("\n3. Splitting data into train/validation/test sets...")
    X_mfcc_train, X_mfcc_temp, X_mel_train, X_mel_temp, y_train, y_temp = train_test_split(
        mfcc_data, mel_data, categorical_labels, test_size=0.3, random_state=42, stratify=categorical_labels
    )
    X_mfcc_val, X_mfcc_test, X_mel_val, X_mel_test, y_val, y_test = train_test_split(
        X_mfcc_temp, X_mel_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_mfcc_train.shape[0]} samples")
    print(f"Validation set: {X_mfcc_val.shape[0]} samples")
    print(f"Test set: {X_mfcc_test.shape[0]} samples")
    
    # Build model
    print("\n4. Building dual-input model...")
    input_shape_mfcc = (X_mfcc_train.shape[1], X_mfcc_train.shape[2])
    input_shape_mel = (X_mel_train.shape[1], X_mel_train.shape[2])
    num_classes = len(le.classes_)
    
    model = build_dual_model(input_shape_mfcc, input_shape_mel, num_classes)
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ModelCheckpoint('model/best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001, verbose=1)
    ]
    
    # Train model
    print("\n5. Training model...")
    history = model.fit(
        [X_mfcc_train, X_mel_train],
        y_train,
        validation_data=([X_mfcc_val, X_mel_val], y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\n6. Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate([X_mfcc_test, X_mel_test], y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    
    # Save final model
    print("\n7. Saving final model...")
    model.save('model/ser_dual_model.h5')
    print("Model saved to 'model/ser_dual_model.h5'")
    
    # Plot training history
    print("\n8. Generating training plots...")
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('model/training_history.png')
    plt.show()
    
    # Classification report
    print("\n9. Classification Report:")
    y_pred = model.predict([X_mfcc_test, X_mel_test])
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    report = classification_report(y_true_classes, y_pred_classes, target_names=le.classes_)
    print(report)
    
    # Save report
    with open('model/classification_report.txt', 'w') as f:
        f.write(report)
    
    print("\n✅ Training completed successfully!")
    print(f"✅ Model saved: model/ser_dual_model.h5")
    print(f"✅ Labels saved: model/labels.pkl")
    print(f"✅ Training plot saved: model/training_history.png")
    print(f"✅ Classification report: model/classification_report.txt")

if __name__ == "__main__":
    import sys
    main()