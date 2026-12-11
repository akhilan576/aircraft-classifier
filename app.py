# main page: upload a photo -> gatekeeper check -> classifier -> show result

import io
import os
import urllib.request
from functools import lru_cache
from flask import Flask, request, render_template, send_file
from PIL import Image, ImageOps
import numpy as np
from config import LABELS, MODELS, SIZE

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# gatekeeper: tiny imagenet model, only job is reject obvious non-aircraft pics fast
@lru_cache(maxsize=1)
def aircraft_gate():
    import tensorflow as tf

    model = tf.keras.applications.MobileNetV2(weights="imagenet")

    @tf.function(input_signature=[tf.TensorSpec((None, None, 3), tf.uint8)])
    def unrelated(pixels):
        pixels = tf.image.resize_with_pad(pixels, 224, 224, antialias=True)
        scores = model(tf.keras.applications.mobilenet_v2.preprocess_input(pixels[None]), training=False)[0]
        # imagenet ids: 404 airliner, 895 warplane, 908 aircraft wing
        aircraft = tf.reduce_sum(tf.gather(scores, [404, 895, 908]))
        return (aircraft < 0.05) & (tf.reduce_max(scores) >= 0.85), aircraft

    return unrelated

def page(message="", status=200, prediction=""):
    return render_template("classifier.html",message=message,prediction=prediction,names=", ".join(LABELS.values())), status

@lru_cache(maxsize=1)
def classifier():
    import tensorflow as tf

    model = tf.keras.models.load_model(MODELS / "aircraft.keras", compile=False)

    @tf.function(input_signature=[tf.TensorSpec((SIZE, SIZE, 3), tf.float32)])
    def predict(pixels):
        # run the photo + its mirror and average -- tiny gain, costs nothing
        batch = tf.stack([pixels, tf.image.flip_left_right(pixels)])
        return tf.reduce_mean(model(batch, training=False), axis=0)

    return predict

@app.errorhandler(413)
def oversized(error):
    return page("Choose a file under 10 MB.",413)

@app.route("/fetch-image", methods=["GET"])
def fetch_image():
    # lets people drag an image straight from google images: browser hands us
    # the URL, we download + convert to jpeg here (avoids CORS + webp headaches).
    # NOTE: demo-grade url fetch -- on a real public deployment lock this down
    # (allowlist domains, block private IPs) or someone will abuse it as a proxy.
    url = request.args.get("url", "")
    if not url.startswith(("http://", "https://")):
        return "bad url", 400
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read(10 * 1024 * 1024 + 1)
        if len(data) > 10 * 1024 * 1024:
            return "image too large", 400
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=90)
            out.seek(0)
        return send_file(out, mimetype="image/jpeg")
    except Exception:
        return "could not fetch that image", 502

@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "GET":
        return page()
    photo = request.files.get("photo")
    if not photo:
        return page("Choose a photo.",400)
    try:
        with Image.open(photo.stream, formats=["JPEG","PNG"]) as image:
            if image.width*image.height > 24000000:
                raise ValueError()
            image = ImageOps.exif_transpose(image).convert("RGB")
    except (ValueError,OSError,Image.DecompressionBombError):
        return page("Choose a valid JPEG or PNG under 24 megapixels.",400)
    if not (MODELS/"aircraft.keras").exists():
        return page("Predictions will be available after training.",503)
    from tensorflow import image as tf_image

    source_pixels = np.asarray(image)
    # blank / solid uploads kept slipping past the gate, cheap check catches them
    is_blank = np.ptp(source_pixels.reshape(-1, 3), axis=0).max() < 5
    unrelated, aircraft_score = aircraft_gate()(source_pixels)
    aircraft_score = float(aircraft_score)
    if is_blank or bool(unrelated):
        return page("No supported aircraft detected (0%).", prediction="unrelated")

    # squashing to square is default (model was trained that way);
    # preserve-aspect exists just for experiments, dont flip it blindly
    if os.environ.get("AIRCRAFT_PRESERVE_ASPECT") == "1":
        pixels = tf_image.resize_with_pad(source_pixels, SIZE, SIZE, antialias=True)
    else:
        pixels = tf_image.resize(source_pixels, (SIZE, SIZE), antialias=True)
    scores = classifier()(pixels).numpy()
    i = int(scores.argmax())
    label = list(LABELS.values())[i]
    score = float(scores[i])
    # TODO: a desktop screenshot once slipped past the gate and got labelled.
    # gate is imagenet-based so it has blind spots -- proper fix is training
    # our own aircraft/non-aircraft classifier. low priority, noted in PAUSED.md
    if aircraft_score < 0.05 and score < 0.50:
        return page("No supported aircraft detected (0%).", prediction="unrelated")
    if score < 0.50:
        # model is basically guessing here -- say so instead of faking a label
        return page(f"Unable to identify this aircraft confidently. Best guess: {label} ({score:.1%}).", prediction="uncertain")
    return page(f"{label} \u00b7 Model confidence {score:.1%}", prediction=list(LABELS)[i])

if __name__ == "__main__":
    # hosts (render/hf/etc) assign $PORT and expect 0.0.0.0, local default stays 5000
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
