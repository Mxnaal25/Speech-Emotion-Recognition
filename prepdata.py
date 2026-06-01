import os
import shutil

# Organize TESS dataset if it's in a different structure
def organize_tess_dataset(source_path, target_path="TESS Toronto emotional speech set data"):
    """Organize TESS dataset into proper structure"""
    
    if not os.path.exists(target_path):
        os.makedirs(target_path)
    
    # Walk through all directories
    for root, dirs, files in os.walk(source_path):
        for file in files:
            if file.endswith('.wav'):
                # Get parent folder name (emotion)
                emotion_folder = os.path.basename(root)
                
                # Create target directory if not exists
                target_dir = os.path.join(target_path, emotion_folder)
                os.makedirs(target_dir, exist_ok=True)
                
                # Copy file
                src_path = os.path.join(root, file)
                dst_path = os.path.join(target_dir, file)
                shutil.copy2(src_path, dst_path)
    
    print(f"Organized dataset into {target_path}")

# Run this first to organize your dataset
# organize_tess_dataset("path/to/your/downloaded/tess/folder")