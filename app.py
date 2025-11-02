import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import pyttsx3
import threading
import tempfile

# -------------------------------
# App title and style
# -------------------------------
st.set_page_config(page_title="AI Personality Mirror", layout="wide")

st.markdown(
    """
    <style>
    body {
        background-color: black;
        color: #00ffcc;
    }
    .title {
        font-size: 42px;
        text-align: center;
        color: #00ffcc;
        text-shadow: 0px 0px 20px #00ffff;
    }
    .greet {
        font-size: 36px;
        text-align: center;
        color: #00ffcc;
        animation: glow 2s infinite alternate;
    }
    @keyframes glow {
        from {text-shadow: 0 0 10px #00ffcc;}
        to {text-shadow: 0 0 30px #00ffff;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">🪞 AI Personality Mirror</div>', unsafe_allow_html=True)

# -------------------------------
# Load model
# -------------------------------
model_path = "cnn_model.onnx"
session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# Class names (update as needed)
class_names = ["asghar", "asrar", "murtaza", "mushahid", "mustafa"]

# -------------------------------
# Text-to-speech setup
# -------------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)
greeted_person = None


def greet(name):
    """Speak greeting asynchronously."""
    global greeted_person
    if greeted_person != name:
        greeted_person = name

        def _speak():
            engine.say(f"Hello {name.capitalize()}, great to see you again!")
            engine.runAndWait()

        threading.Thread(target=_speak, daemon=True).start()


# -------------------------------
# Streamlit webcam UI
# -------------------------------
FRAME_WINDOW = st.image([])

run = st.toggle("📷 Turn Camera On", value=False)
st.write("Click the toggle above to start or stop the live mirror.")

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        st.warning("⚠️ Camera not accessible. Please check your webcam.")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Preprocess image
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    # Run model
    try:
        pred = session.run(None, {input_name: img})
        idx = np.argmax(pred[0])
        name = class_names[idx]
        text = f"Recognized: {name}"

        # Greet
        greet(name)

        # Display overlay
        cv2.putText(
            frame, text, (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3
        )

        # Show name in Streamlit UI
        st.markdown(f'<div class="greet">👋 Hello {name.capitalize()}!</div>', unsafe_allow_html=True)

    except Exception as e:
        cv2.putText(frame, "Error", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show frame
    FRAME_WINDOW.image(frame, channels="BGR")

cap.release()
