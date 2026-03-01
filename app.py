import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

st.set_page_config(layout="wide")

st.title("MRI Brain Tumor Detection using Deep Learning")

model = load_model("model.h5")


# TEMP: print model layers
for layer in model.layers:
    try:
        print(layer.name, layer.output.shape)
    except:
        print(layer.name)
IMG_SIZE = 224


def preprocess(image):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image





def gradcam(img_array):

    last_conv = None
    for layer in reversed(model.layers):
        if 'conv' in layer.name:
            last_conv = layer.name
            break

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_array)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    return heatmap

def overlay_heatmap(heatmap, image):

    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed = heatmap * 0.4 + image
    return np.uint8(superimposed)



# ---------------- DEMO ----------------
st.markdown("### Demo Mode")

d1, d2 = st.columns(2)

demo = None

with d1:
    if st.button("Run Tumor Demo"):
        demo = "demo_images/tumor.jpg"

with d2:
    if st.button("Run Normal Demo"):
        demo = "demo_images/notumor.jpg"


uploaded = st.file_uploader(
    "Upload MRI Image",
    type=["jpg","png","jpeg"]
)

image = None

if demo:
    image = cv2.imread(demo)

elif uploaded:
    file_bytes = np.asarray(
        bytearray(uploaded.read()),
        dtype=np.uint8
    )
    image = cv2.imdecode(file_bytes,1)


# ---------------- PREDICTION ----------------
if image is not None:

    processed = preprocess(image)

    prediction = float(model.predict(processed)[0][0])

    THRESHOLD = 0.75   # tumor confidence threshold

    # ----- Result -----
    if prediction >= THRESHOLD:
        result = "Tumor Detected"
        confidence = prediction * 100
    else:
        result = "No Tumor"
        confidence = (1 - prediction) * 100

    confidence = round(confidence, 2)

    # ----- Risk Level -----
    if result == "Tumor Detected":

        if confidence > 85:
            risk = "High"
        elif confidence > 65:
            risk = "Moderate"
        else:
            risk = "Low"

    else:
        risk = "No Risk"

    # ----- Message -----
    if result == "No Tumor":
        st.success("No abnormal tumor region detected.")
    else:
        st.warning("Suspicious tumor region detected.")

    # ----- GradCAM only if tumor predicted -----
    if result == "Tumor Detected":
        heatmap = gradcam(processed)
        gradcam_img = overlay_heatmap(heatmap, image)
    else:
        gradcam_img = image


    # IMAGES SIDE BY SIDE
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded MRI Scan")
        st.image(image,width=480)

    with col2:
        st.subheader("Grad-CAM Attention Map")
        st.image(gradcam_img,width=480)

    st.divider()

    # =============================
    # DIAGNOSIS STATS
    # =============================
    st.subheader("Diagnosis Summary")

    s1,s2,s3 = st.columns(3)

    s1.metric("Result",result)
    s2.metric("Risk Level",risk)
    s3.metric("Model Confidence",f"{confidence}%")
    st.progress(confidence/100)


    with st.expander("Technical Details"):

        a,b,c,d = st.columns(4)

        a.metric("Accuracy","90%")
        b.metric("Precision","90%")
        c.metric("Recall","89%")
        d.metric("F1 Score","90%")

        try:
            cm=np.load("confusion_matrix.npy")

            fig,ax=plt.subplots()

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No Tumor","Tumor"],
                yticklabels=["No Tumor","Tumor"]
            )

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            st.pyplot(fig)

        except:
            st.info("Confusion matrix not found")


st.sidebar.title("About")

st.sidebar.write("""
Brain tumor detection using CNN.

Steps:
1. MRI preprocessing
2. CNN prediction
3. GradCAM visualization
4. Risk estimation
""")