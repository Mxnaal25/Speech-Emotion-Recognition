import pickle
import tensorflow as tf

# Load the model
print("Loading model...")
model = tf.keras.models.load_model('model/ser_dual_model.h5', compile=False)

# Load labels
with open('model/labels.pkl', 'rb') as f:
    emotions = pickle.load(f)

print(f"\n✅ Model loaded successfully!")
print(f"📊 Model was trained on {len(emotions)} emotions:")
print(f"   {', '.join(emotions)}")

if 'bored' in emotions and 'excited' in emotions and 'question' in emotions:
    print("\n🎉 SUCCESS! MLEND dataset is included!")
    print("   The model now recognizes:")
    print("   - TESS emotions: angry, disgust, fear, happy, neutral, pleasant_surprise, sad")
    print("   - MLEND emotions: bored, excited, neutral, question")
else:
    print("\n⚠️ MLEND emotions not found. Model may only have TESS data.")