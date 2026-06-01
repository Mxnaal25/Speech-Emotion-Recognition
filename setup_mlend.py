import os
import shutil
import kagglehub
from pathlib import Path

print("="*50)
print("Setting up MLEND Dataset")
print("="*50)

# Download MLEND dataset
print("\n1. Downloading MLEND dataset from Kaggle...")
try:
    path = kagglehub.dataset_download("jesusrequena/mlend-spoken-numerals")
    print(f"✅ Downloaded to: {path}")
except Exception as e:
    print(f"❌ Error downloading: {e}")
    print("\nAlternative: Download manually from:")
    print("https://www.kaggle.com/datasets/jesusrequena/mlend-spoken-numerals")
    exit(1)

# Create MLEND directory in your project
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MLEND_DIR = os.path.join(PROJECT_DIR, "MLEND")
os.makedirs(MLEND_DIR, exist_ok=True)

print(f"\n2. Organizing MLEND dataset to: {MLEND_DIR}")

# Explore the downloaded structure
print("\nExploring downloaded files...")
for root, dirs, files in os.walk(path):
    print(f"  {root}")
    if files:
        print(f"    Found {len(files)} files")
        # Show first few files as example
        for f in files[:3]:
            print(f"      - {f}")
        break

# The MLEND dataset has emotions in CSV file
# Let's read the CSV to organize files properly
csv_path = None
for root, dirs, files in os.walk(path):
    if 'MLEndSND_Audio_Attributes.csv' in files:
        csv_path = os.path.join(root, 'MLEndSND_Audio_Attributes.csv')
        break

if csv_path:
    import pandas as pd
    print(f"\n3. Reading CSV file: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"   Columns: {df.columns.tolist()}")
    print(f"   Shape: {df.shape}")
    
    # Find emotion column (might be named differently)
    emotion_col = None
    possible_emotion_cols = ['emotion', 'Emotion', 'label', 'Label', 'class', 'Class']
    for col in possible_emotion_cols:
        if col in df.columns:
            emotion_col = col
            break
    
    if emotion_col:
        print(f"   Using '{emotion_col}' as emotion label")
        unique_emotions = df[emotion_col].unique()
        print(f"   Emotions found: {unique_emotions}")
        
        # Find audio file path column
        audio_col = None
        possible_audio_cols = ['filename', 'file', 'audio_file', 'AudioFile', 'file_path']
        for col in possible_audio_cols:
            if col in df.columns:
                audio_col = col
                break
        
        if audio_col:
            # Create folders for each emotion
            for emotion in unique_emotions:
                emotion_folder = os.path.join(MLEND_DIR, str(emotion).lower())
                os.makedirs(emotion_folder, exist_ok=True)
                print(f"   Created folder: {emotion}")
            
            # Copy files to respective emotion folders
            print("\n4. Copying audio files to emotion folders...")
            for idx, row in df.iterrows():
                emotion = str(row[emotion_col]).lower()
                audio_file = row[audio_col]
                
                # Find the actual audio file path
                audio_path = None
                for root, dirs, files in os.walk(path):
                    if audio_file in files:
                        audio_path = os.path.join(root, audio_file)
                        break
                    # Also check without path
                    base_name = os.path.basename(audio_file)
                    if base_name in files:
                        audio_path = os.path.join(root, base_name)
                        break
                
                if audio_path:
                    dest_folder = os.path.join(MLEND_DIR, emotion)
                    dest_path = os.path.join(dest_folder, f"{emotion}_{idx}.wav")
                    shutil.copy2(audio_path, dest_path)
            
            print(f"   ✅ Copied {len(df)} files")
        else:
            print("   ⚠️ Could not find audio file column")
    else:
        print("   ⚠️ Could not find emotion column in CSV")
else:
    print("\n⚠️ CSV file not found. Looking for audio files directly...")
    # Look for audio files in folders
    for root, dirs, files in os.walk(path):
        if files:
            # Check if folder structure already has emotion names
            folder_name = os.path.basename(root).lower()
            if folder_name in ['bored', 'excited', 'neutral', 'question']:
                dest_folder = os.path.join(MLEND_DIR, folder_name)
                os.makedirs(dest_folder, exist_ok=True)
                for file in files:
                    if file.endswith('.wav'):
                        shutil.copy2(os.path.join(root, file), os.path.join(dest_folder, file))
                print(f"   ✅ Copied {len(files)} files from {folder_name}")

print("\n" + "="*50)
print("MLEND Setup Complete!")
print(f"MLEND dataset is now at: {MLEND_DIR}")
print("\nFolder structure:")
for emotion in os.listdir(MLEND_DIR):
    emotion_path = os.path.join(MLEND_DIR, emotion)
    if os.path.isdir(emotion_path):
        file_count = len([f for f in os.listdir(emotion_path) if f.endswith('.wav')])
        print(f"  {emotion}/ - {file_count} files")
print("="*50)