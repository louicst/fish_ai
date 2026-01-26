# predict_one.py
import json, numpy as np, tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input as rn_pre

MODEL = tf.keras.models.load_model("artifacts/final_fish_model.keras")
LABELS = json.load(open("artifacts/labels.json"))
IMG_SIZE = (224,224)

def predict(path):
    im = Image.open(path).convert("RGB").resize(IMG_SIZE)
    x = rn_pre(np.array(im, dtype=np.float32))[None, ...]
    probs = MODEL.predict(x, verbose=0)[0]
    top = probs.argsort()[-5:][::-1]
    return [(LABELS[i], float(probs[i])) for i in top]

print(predict("lol.png"))