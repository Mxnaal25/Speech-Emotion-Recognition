import tensorflow as tf
import numpy as np
import librosa
import pickle
from keras.layers import Layer

class AttentionLayer(Layer):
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
        return tf.reduce_sum(x * weights, axis=1)

# Load model and labels
model = tf.keras.models.load_model('model/ser_dual_model.h5', 
                                   custom_objects={'AttentionLayer': AttentionLayer})

with open('model/labels.pkl', 'rb') as f:
    emotions = pickle.load(f)

# Test with a single file
def predict_emotion(audio_path):
    audio, sr = librosa.load(audio_path, sr=22050, duration=3)
    
    # Extract features
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Pad/truncate
    max_len = 174
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0,0), (0, max_len - mfcc.shape[1])))
        mel_spec_db = np.pad(mel_spec_db, ((0,0), (0, max_len - mel_spec_db.shape[1])))
    else:
        mfcc = mfcc[:, :max_len]
        mel_spec_db = mel_spec_db[:, :max_len]
    
    mfcc = mfcc.T[np.newaxis, ...]
    mel_spec_db = mel_spec_db.T[np.newaxis, ...]
    
    # Predict
    predictions = model.predict([mfcc, mel_spec_db])
    emotion_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    return emotions[emotion_idx], confidence

# Test
emotion, confidence = predict_emotion("path/to/test/audio.wav")
print(f"Predicted emotion: {emotion} (confidence: {confidence:.2f})")