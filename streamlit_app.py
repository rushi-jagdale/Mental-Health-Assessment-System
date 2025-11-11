import streamlit as st
import joblib
import numpy as np
from PIL import Image
import librosa
import os
import sounddevice as sd
from scipy.io.wavfile import write
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
import google.generativeai as genai
from dotenv import load_dotenv
import io

# Load models and vectorizers
text_model = joblib.load("mental_health_model_svm.pkl")
text_vectorizer = joblib.load("mental_health_model_vectorizer.pkl")

audio_model = joblib.load("audio_model_lightgbm.pkl")
audio_scaler = joblib.load("audio_model_scaler.pkl")

image_model = load_model("facial_emotion_model.h5")

# Label mappings
text_labels = {0: "Stress", 1: "Depression", 2: "Bipolar", 3: "Personality", 4: "Anxiety"}
audio_labels = {0: "neutral", 1: "calm", 2: "happy", 3: "sad", 4: "angry", 5: "fearful", 6: "disgust", 7: "surprised"}
image_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'sad', 5: 'surprised', 6: 'neutral'}

# Emoji map
emoji_map = {
    "Stress": "😖", "Depression": "😢", "Bipolar": "😵‍💫", "Personality": "🧠", "Anxiety": "😰",
    "neutral": "😐", "calm": "😌", "happy": "😊", "sad": "😢", "angry": "😠",
    "fearful": "😨", "disgust": "🤢", "surprised": "😲", "fear": "😨"
}

# Gemini setup (replace key securely)

# Load environment variables from .env
load_dotenv()

# Get the Gemini API key from environment
api_key = os.getenv("GEMINI_API_KEY")

# Configure Gemini securely
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file.")
    
genai.configure(api_key=api_key)
gemini_model = genai.GenerativeModel('gemini-2.0-flash')

def generate_gemini_feedback(predicted_emotion, probabilities):
    prompt = f"""The detected emotion is: {predicted_emotion}.
Associated probabilities: {probabilities}.
Provide a professional and empathetic message encouraging emotional awareness and seeking help if needed. in short 3 lines"""
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating Gemini response: {e}"

def extract_audio_features(audio_file):
    try:
        y, sr = librosa.load(audio_file, sr=None)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)[0]
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr).T, axis=0)[0]
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr).T, axis=0)[0]
        zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)[0]
        mel_spec = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
        return np.concatenate([mfccs, chroma, [spectral_centroid, spectral_bandwidth, rolloff, zcr], mel_spec])
    except Exception as e:
        return None
    
def predict_emotion(model, image_data):
    """
    Predicts the emotion in a single image.

    Args:
        model (tf.keras.Model): Trained CNN model.
        image_data (bytes):  image data.

    Returns:
        str: Predicted emotion label, or None on error.
    """

    img = Image.open(io.BytesIO(image_data)).resize((48, 48)).convert('L')
    img_array = np.array(img)
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = np.expand_dims(img_array, axis=-1)
    predictions = model.predict(img_array)
    predicted_label = np.argmax(predictions)
    emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'sad', 5: 'surprised', 6: 'neutral'}
    predicted_emotion = emotion_labels.get(predicted_label, "Unknown")
    probabilities = predictions[0].tolist()
    return predicted_emotion, probabilities   

def predict_image_emotion(image_file):
    img = Image.open(image_file).convert('L').resize((48, 48))
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(np.expand_dims(img_array, axis=0), axis=-1)
    predictions = image_model.predict(img_array)
    return image_labels[np.argmax(predictions)], predictions[0].tolist()

def record_audio(duration=5, sample_rate=44100):
    st.info(f"Recording for {duration} seconds...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    temp_path = "temp_recorded.wav"
    write(temp_path, sample_rate, audio)
    st.success("Recording finished!")
    return temp_path

def main():
    st.set_page_config(page_title="AI Mental Health Support", layout="centered")
    st.title("🧠 Multi-Modal Emotion Recognition System")
    st.write("This application detects emotional states from **Text**, **Audio**, or **Image** input and provides supportive feedback using **Google Gemini AI**.")

    option = st.radio("Choose Input Type", ["Text", "Audio", "Image"])

     # --- Audio Input text Analysis ---

    if option == "Text":
        user_text = st.text_area("📄 Enter your text here:")
        if st.button("Analyze Text"):
            if user_text:
                vec = text_vectorizer.transform([user_text])
                pred = text_model.predict(vec)[0]
                proba = text_model.predict_proba(vec)[0]
                emotion = text_labels[pred]
                st.write(f"**Predicted Emotion:** {emotion} {emoji_map.get(emotion, '')}")
                # st.write("**Probabilities:**")
                # st.json({text_labels[i]: float(p) for i, p in enumerate(proba)})
                feedback = generate_gemini_feedback(emotion, proba.tolist())
                st.write("**Gemini Feedback:**")
                st.write(feedback)

      # --- Audio Input and Analysis ---           

    elif option == "Audio":
        input_method = st.radio("Audio Input Method", ["Upload File", "Record Audio"])

        if input_method == "Upload File":
            audio_file = st.file_uploader("🎙️ Upload a `.wav` audio file", type=['wav'])
            if st.button("Analyze Audio") and audio_file is not None:
                features = extract_audio_features(audio_file)
                if features is not None:
                    scaled = audio_scaler.transform([features])
                    pred = audio_model.predict(scaled)[0]
                    proba = audio_model.predict_proba(scaled)[0]
                    emotion = audio_labels[pred]
                    st.write(f"**Predicted Emotion:** {emotion} {emoji_map.get(emotion, '')}")
                    # st.write("**Probabilities:**")
                    # st.json({audio_labels[i]: float(p) for i, p in enumerate(proba)})
                    feedback = generate_gemini_feedback(emotion, proba.tolist())
                    st.write("**Gemini Feedback:**")
                    st.write(feedback)
                else:
                    st.error("⚠️ Could not extract features from the audio.")

        elif input_method == "Record Audio":
            duration = st.slider("Recording Duration (seconds)", 3, 10, 5)
            if st.button("Start Recording"):
                temp_audio_path = record_audio(duration)
                features = extract_audio_features(temp_audio_path)
                if features is not None:
                    scaled = audio_scaler.transform([features])
                    pred = audio_model.predict(scaled)[0]
                    proba = audio_model.predict_proba(scaled)[0]
                    emotion = audio_labels[pred]
                    st.write(f"**Predicted Emotion:** {emotion} {emoji_map.get(emotion, '')}")
                    # st.write("**Probabilities:**")
                    # st.json({audio_labels[i]: float(p) for i, p in enumerate(proba)})
                    feedback = generate_gemini_feedback(emotion, proba.tolist())
                    st.write("**Gemini Feedback:**")
                    st.write(feedback)
                    os.remove(temp_audio_path)
                else:
                    st.error("⚠️ Failed to extract audio features.")

    # --- Image Input and Analysis ---

    elif option == "Image":
    
    
        image_file = st.file_uploader("📷 Upload a face image (jpg/jpeg/png)", type=None)
        
        if st.button("Analyze Image"):
            if image_file is not None:
                try:
                    import imghdr
                    image_file.seek(0)
                    image_bytes = image_file.read()
                    file_type = imghdr.what(None, image_bytes)

                    if file_type not in ["jpeg", "png"]:
                        st.error(f"❌ File is not a valid image. Detected type: {file_type}")
                        return

                    predicted_emotion, proba = predict_emotion(image_model, image_bytes)

                    st.image(Image.open(io.BytesIO(image_bytes)), caption="Uploaded Image", width=200)
                    st.write(f"**Predicted Emotion:** {predicted_emotion} {emoji_map.get(predicted_emotion, '')}")
                  
                    feedback = generate_gemini_feedback(predicted_emotion, proba)
                    st.write("**Gemini Feedback:**")
                    st.write(feedback)

                except Exception as e:
                    st.error(f"❌ Error: {e}")
            else:
                st.warning("⚠️ Please upload a valid image file.")


        # if st.button("Analyze Image") and image_file is not None:
        #     emotion, proba = predict_image_emotion(image_file)
        #     st.write(f"**Predicted Emotion:** {emotion} {emoji_map.get(emotion, '')}")
        #     # st.write("**Probabilities:**")
        #     # st.json({image_labels[i]: float(p) for i, p in enumerate(proba)})
        #     feedback = generate_gemini_feedback(emotion, proba)
        #     st.write("**Gemini Feedback:**")
        #     st.write(feedback)

if __name__ == "__main__":
    main()
