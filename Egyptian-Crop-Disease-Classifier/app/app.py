from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import tempfile
from PIL import Image
import joblib
from src.features import extract_features
from src.cnn_utils import load_cnn, predict_cnn_image

ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Leaf Disease Classifier",page_icon="🌿",layout="centered")
st.title("🌿 Crop Leaf-Disease Classifier")
st.caption("Student research prototype — predictions are not a substitute for expert diagnosis.")
uploaded=st.file_uploader("Upload a leaf image",type=["jpg","jpeg","png","webp"])
model_choice=st.selectbox("Choose model",["ResNet18 transfer learning","HSV + LBP + kNN"])
if uploaded:
    image=Image.open(uploaded).convert("RGB")
    st.image(image,caption="Uploaded image",use_container_width=True)
    if st.button("Classify image",type="primary"):
        suffix=Path(uploaded.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
            image.save(tmp.name); image_path=tmp.name
        try:
            if model_choice.startswith("ResNet"):
                model_path=ROOT/"models/resnet18_leaf_classifier.pth"
                labels=ROOT/"data/splits/labels.json"
                if not model_path.exists() or not labels.exists():
                    st.error("CNN model not found. Train it first using scripts/train_cnn.py.")
                else:
                    model,classes,device=load_cnn(model_path,labels)
                    predictions=predict_cnn_image(image_path,model,classes,device)
                    st.subheader("Prediction")
                    st.write(f"**{predictions[0][0]}** — {predictions[0][1]*100:.1f}%")
                    st.write("Top predictions")
                    st.dataframe([{"Class":c,"Score":round(v,4)} for c,v in predictions[:5]],use_container_width=True)
            else:
                model_path=ROOT/"models/knn_pipeline.joblib"
                if not model_path.exists():
                    st.error("kNN model not found. Train it first using scripts/train_knn.py.")
                else:
                    model=joblib.load(model_path)
                    pred=model.predict(extract_features(image_path).reshape(1,-1))[0]
                    st.subheader("Prediction")
                    st.write(f"**{pred}**")
        finally:
            Path(image_path).unlink(missing_ok=True)
st.divider()
st.warning("A model may be wrong, especially on unfamiliar field images, mixed symptoms, poor lighting, or diseases absent from its training classes. Seek qualified agricultural advice.")
