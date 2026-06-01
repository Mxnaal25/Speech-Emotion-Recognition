import os
import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, GRU, Dense, Dropout,
    Bidirectional, Conv1D, MaxPooling1D, concatenate
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import pickle
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# CONFIGURATION
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

possible_paths = [
    os.path.join(SCRIPT_DIR, "TESS Toronto emotional speech set data"),
    os.path.join(SCRIPT_DIR, "TESS Toronto emotional speech set data",
                 "TESS Toronto emotional speech set data"),
    os.path.join(SCRIPT_DIR, "TESS_Toronto_emotional_speech_set"),
    os.path.join(SCRIPT_DIR, "tess"),
]

DATA_PATH = None
for path in possible_paths:
    if os.path.exists(path):
        DATA_PATH = path
        print(f"Found TESS dataset at: {DATA_PATH}")
        break

if DATA_PATH is None:
    for item in os.listdir(SCRIPT_DIR):
        item_path = os.path.join(SCRIPT_DIR, item)
        if "TESS" in item and os.path.isdir(item_path):
            DATA_PATH = item_path
            print(f"Found TESS dataset at: {DATA_PATH}")
            break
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
    print(f"Script directory: {SCRIPT_DIR}")
    print("Contents:")
    for item in os.listdir(SCRIPT_DIR):
        print(f"  - {item}")
    sys.exit(1)

AUGMENT      = True
NOISE_FACTOR = 0.005
SAMPLE_RATE  = 22050
DURATION     = 3
N_MFCC       = 40
N_MELS       = 128
MAX_PAD_LEN  = 174

print(f"TESS path : {DATA_PATH}  (exists: {os.path.exists(DATA_PATH)})")

# ============================================================
# AUGMENTATION
# ============================================================
def add_background_noise(audio, noise_factor=NOISE_FACTOR):
    return audio + noise_factor * np.random.randn(len(audio))

def shift_audio(audio, shift_max=0.3):
    shift = int(len(audio) * shift_max * np.random.uniform())
    if shift > 0:
        aug = np.roll(audio, shift)
        aug[:shift] = 0
        return aug
    return audio

def change_pitch(audio, sr, n_steps=2):
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

def change_speed(audio, speed_factor=0.9):
    return librosa.effects.time_stretch(audio, rate=speed_factor)

def augment_audio(audio, sr):
    choice = np.random.choice(['noise', 'shift', 'pitch', 'speed', 'none'])
    if choice == 'noise':
        return add_background_noise(audio)
    elif choice == 'shift':
        return shift_audio(audio)
    elif choice == 'pitch' and len(audio) > 0:
        return change_pitch(audio, sr)
    elif choice == 'speed':
        return change_speed(audio)
    return audio

# ============================================================
# FEATURE EXTRACTION
# ============================================================
def extract_features(file_path, augment=False, sr=SAMPLE_RATE):
    """Return (mfcc.T, mel_db.T) both shape (MAX_PAD_LEN, features), or (None, None)."""
    try:
        audio, sr = librosa.load(file_path, sr=sr, duration=DURATION, mono=True)

        target = sr * DURATION
        if len(audio) < target:
            audio = np.pad(audio, (0, target - len(audio)))
        else:
            audio = audio[:target]

        if augment:
            audio = augment_audio(audio, sr)

        mfcc    = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS)
        mel_db  = librosa.power_to_db(mel_spec, ref=np.max)

        if mfcc.shape[1] < MAX_PAD_LEN:
            mfcc   = np.pad(mfcc,   ((0, 0), (0, MAX_PAD_LEN - mfcc.shape[1])))
            mel_db = np.pad(mel_db, ((0, 0), (0, MAX_PAD_LEN - mel_db.shape[1])))
        else:
            mfcc   = mfcc[:, :MAX_PAD_LEN]
            mel_db = mel_db[:, :MAX_PAD_LEN]

        return mfcc.T, mel_db.T

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None, None

# ============================================================
# LOAD TESS DATASET
# ============================================================
def load_tess_dataset(data_path, augment_data=False):
    mfcc_features, mel_features, emotions = [], [], []

    if not os.path.exists(data_path):
        print(f"Error: TESS path '{data_path}' does not exist!")
        return np.array([]), np.array([]), np.array([])

    emotion_folders = [f for f in os.listdir(data_path)
                       if os.path.isdir(os.path.join(data_path, f))]
    print(f"TESS: found {len(emotion_folders)} folders: {emotion_folders}")

    # Handle one extra nesting level
    if len(emotion_folders) == 0:
        for item in os.listdir(data_path):
            item_path = os.path.join(data_path, item)
            if os.path.isdir(item_path):
                sub = [f for f in os.listdir(item_path)
                       if os.path.isdir(os.path.join(item_path, f))]
                if sub:
                    data_path = item_path
                    emotion_folders = sub
                    break

    emotion_map = {}
    for folder in emotion_folders:
        fl = folder.lower()
        if   'angry'   in fl: emotion_map[folder] = 'angry'
        elif 'disgust' in fl: emotion_map[folder] = 'disgust'
        elif 'fear'    in fl: emotion_map[folder] = 'fear'
        elif 'happy'   in fl: emotion_map[folder] = 'happy'
        elif 'pleasant' in fl: emotion_map[folder] = 'pleasant_surprise'
        elif 'sad'     in fl: emotion_map[folder] = 'sad'
        elif 'neutral' in fl: emotion_map[folder] = 'neutral'

    print(f"TESS: mapped {len(emotion_map)} emotion folders")

    for folder, emotion in emotion_map.items():
        folder_path = os.path.join(data_path, folder)
        files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
        print(f"  TESS {emotion} ({folder}): {len(files)} files")
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            mfcc, mel = extract_features(fpath, augment=False)
            if mfcc is not None:
                mfcc_features.append(mfcc)
                mel_features.append(mel)
                emotions.append(emotion)
            if augment_data:
                mfcc_a, mel_a = extract_features(fpath, augment=True)
                if mfcc_a is not None:
                    mfcc_features.append(mfcc_a)
                    mel_features.append(mel_a)
                    emotions.append(emotion)

    if not mfcc_features:
        print("ERROR: No TESS features extracted!")
        return np.array([]), np.array([]), np.array([])

    return np.array(mfcc_features), np.array(mel_features), np.array(emotions)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================
def build_dual_model(input_shape_mfcc, input_shape_mel, num_classes):
    # Branch 1 — MFCC
    input_mfcc = Input(shape=input_shape_mfcc, name='mfcc_input')
    x1 = Conv1D(64,  3, activation='relu', padding='same')(input_mfcc)
    x1 = MaxPooling1D(2)(x1)
    x1 = Conv1D(128, 3, activation='relu', padding='same')(x1)
    x1 = MaxPooling1D(2)(x1)
    x1 = Bidirectional(GRU(64, return_sequences=True))(x1)
    x1 = Bidirectional(GRU(32))(x1)
    x1 = Dropout(0.5)(x1)

    # Branch 2 — Mel spectrogram
    input_mel = Input(shape=input_shape_mel, name='mel_input')
    x2 = Conv1D(64,  3, activation='relu', padding='same')(input_mel)
    x2 = MaxPooling1D(2)(x2)
    x2 = Conv1D(128, 3, activation='relu', padding='same')(x2)
    x2 = MaxPooling1D(2)(x2)
    x2 = Bidirectional(GRU(64, return_sequences=True))(x2)
    x2 = Bidirectional(GRU(32))(x2)
    x2 = Dropout(0.5)(x2)

    merged = concatenate([x1, x2])
    x = Dense(128, activation='relu')(merged)
    x = Dropout(0.5)(x)
    x = Dense(64,  activation='relu')(x)
    output = Dense(num_classes, activation='softmax', name='emotion_output')(x)

    return Model(inputs=[input_mfcc, input_mel], outputs=output)

# ============================================================
# ATTENTION LAYER (kept for load compatibility)
# ============================================================
class AttentionLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight',
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        super().build(input_shape)

    def call(self, x):
        score   = tf.nn.tanh(tf.matmul(x, self.W))
        weights = tf.nn.softmax(score, axis=1)
        return tf.reduce_sum(x * weights, axis=1)

    def get_config(self):
        return super().get_config()

# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================
def main():
    print("=" * 50)
    print("TESS Speech Emotion Recognition Training")
    print("=" * 50)

    # Load TESS dataset
    print("\n1. Loading TESS dataset...")
    mfcc_data, mel_data, emotion_labels = load_tess_dataset(DATA_PATH, augment_data=AUGMENT)

    if len(mfcc_data) == 0:
        print("ERROR: No data loaded. Check dataset path.")
        return

    print(f"\nLoaded {len(emotion_labels)} samples")
    print(f"Emotions found: {np.unique(emotion_labels)}")
    print(f"MFCC shape: {mfcc_data.shape}")
    print(f"Mel shape: {mel_data.shape}")

    # Encode labels
    print("\n2. Encoding labels...")
    le = LabelEncoder()
    encoded_labels = le.fit_transform(emotion_labels)
    categorical_labels = to_categorical(encoded_labels)

    print(f"Classes ({len(le.classes_)}): {le.classes_.tolist()}")

    # Save labels
    os.makedirs('model', exist_ok=True)
    with open('model/labels.pkl', 'wb') as f:
        pickle.dump(le.classes_, f)
    print("Labels saved to model/labels.pkl")

    # Split data
    print("\n3. Splitting data...")
    X_mfcc_tr, X_mfcc_tmp, X_mel_tr, X_mel_tmp, y_tr, y_tmp = train_test_split(
        mfcc_data, mel_data, categorical_labels,
        test_size=0.3, random_state=42, stratify=categorical_labels
    )
    X_mfcc_val, X_mfcc_te, X_mel_val, X_mel_te, y_val, y_te = train_test_split(
        X_mfcc_tmp, X_mel_tmp, y_tmp,
        test_size=0.5, random_state=42, stratify=y_tmp
    )
    print(f"  Train: {X_mfcc_tr.shape[0]} samples")
    print(f"  Validation: {X_mfcc_val.shape[0]} samples")
    print(f"  Test: {X_mfcc_te.shape[0]} samples")

    # Build model
    print("\n4. Building model...")
    model = build_dual_model(
        input_shape_mfcc=(X_mfcc_tr.shape[1], X_mfcc_tr.shape[2]),
        input_shape_mel=(X_mel_tr.shape[1], X_mel_tr.shape[2]),
        num_classes=len(le.classes_)
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Train model
    print("\n5. Training model...")
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint('model/best_model.h5', monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-5, verbose=1),
    ]
    
    history = model.fit(
        [X_mfcc_tr, X_mel_tr], y_tr,
        validation_data=([X_mfcc_val, X_mel_val], y_val),
        epochs=100, batch_size=32,
        callbacks=callbacks, verbose=1
    )

    # Evaluate
    print("\n6. Evaluating on test set...")
    test_loss, test_acc = model.evaluate([X_mfcc_te, X_mel_te], y_te, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    # Save final model
    print("\n7. Saving final model...")
    model.save('model/ser_dual_model.h5')
    print("Saved to model/ser_dual_model.h5")

    # Plot training history
    print("\n8. Plotting training history...")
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
    y_pred = model.predict([X_mfcc_te, X_mel_te])
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_te, axis=1)

    report = classification_report(y_true_classes, y_pred_classes,
                                   target_names=le.classes_)
    print(report)
    
    with open('model/classification_report.txt', 'w') as f:
        f.write(report)

    print("\n" + "=" * 50)
    print("✅ TRAINING COMPLETE!")
    print("=" * 50)
    print("Files saved:")
    print("  • model/ser_dual_model.h5")
    print("  • model/labels.pkl")
    print("  • model/training_history.png")
    print("  • model/classification_report.txt")
    print("\nTo use the model, run:")
    print("  python app.py")
    print("=" * 50)

if __name__ == "__main__":
    main()