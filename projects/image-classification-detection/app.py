from flask import Flask, request, render_template_string
from PIL import Image
import numpy as np
import io
import os

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
classifier = None

PAGE = """
<!doctype html><title>Image AI Demo</title>
<style>body{font:16px Arial;max-width:760px;margin:40px auto;padding:0 18px}
.card{background:#f4f6fa;padding:20px;border-radius:10px}button{padding:10px 16px}
img{max-width:100%;max-height:420px}li{margin:7px 0}</style>
<h1>Image Classification & Object Detection</h1>
<div class="card"><form method="post" enctype="multipart/form-data">
<input type="file" name="image" accept="image/*" required><button>Analyze image</button></form></div>
{% if error %}<p>{{error}}</p>{% endif %}
{% if image %}<h2>Uploaded image</h2><img src="data:image/jpeg;base64,{{image}}">
<h2>Image classification</h2><ol>{% for label, score in predictions %}<li>{{label}} — {{score}}%</li>{% endfor %}</ol>
<h2>Object detection</h2><p>{{detection}}</p>{% endif %}
<p><small>Pretrained model demo; predictions can be incorrect.</small></p>
"""

def get_classifier():
    global classifier
    if classifier is None:
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
        classifier = MobileNetV2(weights="imagenet")
    return classifier

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template_string(PAGE, error=None, image=None, predictions=[], detection=None)
    file = request.files.get("image")
    if not file:
        return render_template_string(PAGE, error="Please choose an image.", image=None, predictions=[], detection=None)
    try:
        image = Image.open(file.stream).convert("RGB")
        image.thumbnail((900, 900))
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
        model = get_classifier()
        batch = np.expand_dims(np.array(image.resize((224, 224)), dtype=np.float32), axis=0)
        scores = model.predict(preprocess_input(batch), verbose=0)
        decoded = decode_predictions(scores, top=5)[0]
        predictions = [(label.replace("_", " "), round(float(score) * 100, 1)) for _, label, score in decoded]
        detection = "YOLO weights not configured. Add yolov8n.pt to this folder to enable object detection."
        try:
            from ultralytics import YOLO
            weights = os.path.join(os.path.dirname(__file__), "yolov8n.pt")
            if os.path.exists(weights):
                result = YOLO(weights).predict(np.array(image), verbose=False)[0]
                labels = []
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    labels.append(f"{result.names[cls_id]} ({conf:.0%})")
                detection = ", ".join(labels) if labels else "No objects detected."
        except Exception as exc:
            detection = f"YOLO unavailable: {exc.__class__.__name__}"
        import base64
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return render_template_string(PAGE, error=None, image=encoded,
                                      predictions=predictions, detection=detection)
    except Exception as exc:
        return render_template_string(PAGE, error=f"Could not analyze image: {exc}",
                                      image=None, predictions=[], detection=None)

if __name__ == "__main__":
    app.run(port=5001, debug=True)
