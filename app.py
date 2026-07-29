import os
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from google import genai

# --- PAGE SETUP ---
st.set_page_config(
    page_title="AgriCare - Leaf Disease Advisory",
    page_icon="🌾",
    layout="wide"
)

# Hide technical developer header/footer
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.title("🌾 Farmers' Leaf Disease & Advisory Portal")
st.write("Upload a clear photo of your plant leaf to get an instant diagnosis and treatment guide.")

# --- LOAD LOCAL TENSORFLOW MODEL ---
@st.cache_resource
def load_custom_model():
    model_path = 'plant_disease_model.h5'
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_custom_model()

# List of all 38 classes from PlantVillage
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# Actionable care database for supported crops
REMEDIES_DATABASE = {
    'Late_blight': {
        'organic': "Spray neem oil solution (5ml/L) or copper hydroxide. Remove affected leaves immediately.",
        'chemical': "Apply Mancozeb (2g/L) or Chlorothalonil fungicide early in the morning.",
        'prevention': "Avoid overhead sprinkler irrigation. Ensure wide plant spacing for airflow."
    },
    'Early_blight': {
        'organic': "Apply bio-fungicides containing Bacillus subtilis or compost tea.",
        'chemical': "Spray Difenoconazole or Azoxystrobin based fungicides.",
        'prevention': "Mulch the soil base to prevent soil spores from splashing onto lower leaves."
    },
    'Bacterial_spot': {
        'organic': "Apply copper-based sprays mixed with liquid soap solution.",
        'chemical': "Use Streptomycin sulfate combined with copper oxychloride sprays.",
        'prevention': "Use certified disease-free seeds and practice crop rotation every 2 years."
    },
    'Powdery_mildew': {
        'organic': "Spray a solution of baking soda (1 tbsp/L water) or diluted milk whey (1:9 ratio).",
        'chemical': "Apply Sulfur-based fungicides or Myclobutanil.",
        'prevention': "Ensure the crop gets full sunlight and reduce nitrogen fertilizer overuse."
    },
    'healthy': {
        'organic': "No disease detected! Continue using organic compost and adequate watering.",
        'chemical': "No chemical treatment needed.",
        'prevention': "Keep field free of weeds and inspect leaves weekly."
    }
}

def get_remedy_info(disease_name):
    for key in REMEDIES_DATABASE:
        if key.lower() in disease_name.lower():
            return REMEDIES_DATABASE[key]
    return REMEDIES_DATABASE['healthy']

# --- GEMINI FALLBACK FOR OTHER CROP SPECIES ---
def analyze_with_gemini(image):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "Gemini API key is not set. Please set the GEMINI_API_KEY environment variable to analyze non-supported crops."
    
    try:
        client = genai.Client(api_key=api_key)
        prompt = """
        You are an expert agricultural advisor. Analyze this leaf image for a farmer.
        1. Identify the crop/plant species.
        2. Identify if it is healthy or has a disease (name the disease clearly).
        3. Provide 3 action steps for the farmer:
           - Organic/Eco-Friendly Treatments
           - Recommended Chemical Treatments (with safe usage guidelines)
           - Preventive Measures
        Keep the language simple, direct, and farmer-friendly.
        """
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[image, prompt]
        )
        return response.text
    except Exception as e:
        return f"Error using AI analysis: {str(e)}"

# --- MAIN FARMER UI FLOW ---
st.markdown("### 📷 Step 1: Take or Upload Photo")
uploaded_file = st.file_uploader("Upload leaf photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, caption="Uploaded Leaf", use_container_width=True)
    
    with col2:
        st.markdown("### 🔍 Step 2: Select Plant Type")
        mode = st.radio(
            "Is your crop one of these supported species? (Apple, Corn, Grape, Peach, Pepper, Potato, Strawberry, Tomato)",
            ["Yes (Use Built-in Fast Model)", "No (Other Plant: Rice, Mango, Wheat, Cotton, etc.)"]
        )
        
        analyze_btn = st.button("🌱 Get Diagnosis & Treatment Plan", type="primary")

    if analyze_btn:
        st.markdown("---")
        st.markdown("## 📊 Step 3: Diagnosis Report")
        
        if "Yes" in mode:
            if model is None:
                st.error("Model file `plant_disease_model.h5` not found in root directory!")
            else:
                # Preprocess image for MobileNetV2 (224x224, /255.0)
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized) / 255.0
                img_reshape = np.expand_dims(img_array, axis=0)
                
                predictions = model.predict(img_reshape)
                class_idx = np.argmax(predictions)
                confidence = float(np.max(predictions) * 100)
                raw_label = CLASS_NAMES[class_idx]
                
                clean_label = raw_label.replace('___', ' - ').replace('_', ' ')
                
                st.success(f"**Diagnosis:** {clean_label}")
                st.info(f"**Model Confidence:** {confidence:.2f}%")
                
                remedies = get_remedy_info(raw_label)
                
                t1, t2, t3 = st.tabs(["🍃 Organic Remedies", "🧪 Chemical Solutions", "🛡️ Prevention & Care"])
                with t1:
                    st.write(remedies['organic'])
                with t2:
                    st.write(remedies['chemical'])
                with t3:
                    st.write(remedies['prevention'])
                    
        else:
            with st.spinner("Analyzing plant leaf with AI..."):
                report = analyze_with_gemini(image)
                st.markdown(report)