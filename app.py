from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import librosa
import tensorflow as tf
import pickle
import os
import tempfile

app = Flask(__name__)
CORS(app)

# Custom Attention Layer (must match training)
class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='random_normal',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        score = tf.nn.tanh(tf.matmul(x, self.W))
        weights = tf.nn.softmax(score, axis=1)
        return tf.reduce_sum(x * weights, axis=1)
    
    def get_config(self):
        return super(AttentionLayer, self).get_config()

# Load model and labels
print("Loading model...")
model = tf.keras.models.load_model(
    'model/ser_dual_model.h5',
    custom_objects={'AttentionLayer': AttentionLayer}
)
print("Model loaded!")

with open('model/labels.pkl', 'rb') as f:
    emotions = pickle.load(f)
print(f"Emotions: {list(emotions)}")

# Configuration
SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40
N_MELS = 128
MAX_PAD_LEN = 174

def extract_features(audio_path):
    try:
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        
        target_length = SAMPLE_RATE * DURATION
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]
        
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        if mfcc.shape[1] < MAX_PAD_LEN:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_PAD_LEN - mfcc.shape[1])))
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, MAX_PAD_LEN - mel_spec_db.shape[1])))
        else:
            mfcc = mfcc[:, :MAX_PAD_LEN]
            mel_spec_db = mel_spec_db[:, :MAX_PAD_LEN]
        
        mfcc = mfcc.T
        mel_spec_db = mel_spec_db.T
        
        mfcc = np.expand_dims(mfcc, axis=0)
        mel_spec_db = np.expand_dims(mel_spec_db, axis=0)
        
        return mfcc, mel_spec_db
    except Exception as e:
        print(f"Error: {e}")
        return None, None

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'emotions': emotions.tolist()})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'audio' not in request.files:
            return jsonify({'success': False, 'error': 'No audio file'}), 400
        
        audio_file = request.files['audio']
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            audio_file.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        try:
            mfcc_features, mel_features = extract_features(tmp_path)
            
            if mfcc_features is None:
                return jsonify({'success': False, 'error': 'Feature extraction failed'}), 500
            
            predictions = model.predict([mfcc_features, mel_features], verbose=0)
            predicted_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_idx]) * 100
            predicted_emotion = emotions[predicted_idx]
            
            all_predictions = {
                emotion: float(pred) * 100 
                for emotion, pred in zip(emotions, predictions[0])
            }
            all_predictions = dict(sorted(all_predictions.items(), key=lambda x: x[1], reverse=True))
            
            return jsonify({
                'success': True,
                'predicted_emotion': predicted_emotion,
                'confidence': confidence,
                'all_predictions': all_predictions
            })
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Speech Emotion Recognition API Server")
    print("="*50)
    print("Starting server...")
    print("Open http://localhost:5000/health to test")
    print("Press Ctrl+C to stop")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)