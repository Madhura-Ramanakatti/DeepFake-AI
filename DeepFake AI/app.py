from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from pathlib import Path
import uuid
import time

# Import the dual-pillar prediction services
from services.model_service import predict_image
from services.synthetic_service import predict_synthetic_image
from services.video_service import analyze_video

app = Flask(__name__)

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "mp4", "mov", "avi", "webm"}
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "webm"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/scanner")
def scanner():
    return render_template("scanner.html")


@app.route("/api/scan", methods=["POST"])
def scan_media():
    # Support both 'file' and 'media' input parameter names seamlessly
    file = request.files.get("file") or request.files.get("media")

    if not file:
        return jsonify({
            "success": False,
            "message": "No file was provided."
        }), 400

    if not file.filename:
        return jsonify({
            "success": False,
            "message": "Please select a file."
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": "Unsupported file type."
        }), 400

    original_name = secure_filename(file.filename)

    if not original_name:
        return jsonify({
            "success": False,
            "message": "Invalid filename."
        }), 400

    extension = original_name.rsplit(".", 1)[1].lower()
    stored_name = f"{uuid.uuid4().hex}.{extension}"
    destination = UPLOAD_DIR / stored_name

    try:
        file.save(destination)
    except OSError:
        app.logger.exception("Could not save uploaded file")
        return jsonify({
            "success": False,
            "message": "The server could not save the uploaded file."
        }), 500

    # -------------------------------------------------------------
    # Image Analysis via Dual-Pillars (Facial + Synthetic Models)
    # -------------------------------------------------------------
    if extension in IMAGE_EXTENSIONS:
        t0 = time.perf_counter()

        # Pillar 1: Facial Manipulation Detection (Celeb-DF ViT)
        facial_pred = predict_image(destination)
        if not facial_pred.get("success"):
            return jsonify({
                "success": False,
                "message": facial_pred.get("error", "Error during facial model prediction.")
            }), 500

        # Pillar 2: Generative Synthetic AI Detection (CIFAKE ViT)
        synthetic_pred = predict_synthetic_image(destination)
        if not synthetic_pred.get("success"):
            return jsonify({
                "success": False,
                "message": synthetic_pred.get("error", "Error during synthetic model prediction.")
            }), 500

        total_time_ms = round((time.perf_counter() - t0) * 1000, 2)

        f_label = facial_pred["prediction"]             # "REAL" or "FAKE"
        s_label = synthetic_pred["prediction"]          # "AI_GENERATED" or "REAL_PHOTO"

        # Composite explainable interpretation of agreement or disagreement
        if f_label == "REAL" and s_label == "AI_GENERATED":
            comp_title = "AI-Generated Image (No Facial Splice)"
            comp_explanation = (
                "No face-swap or splice seams were detected, but the overall image displays strong "
                "patterns of full-canvas generative AI synthesis (e.g. Midjourney, DALL-E, or Stable Diffusion)."
            )
        elif f_label == "FAKE" and s_label == "REAL_PHOTO":
            comp_title = "Manipulated Image (Facial Deepfake)"
            comp_explanation = (
                "The image appears to be based on an authentic photograph, but facial features exhibit "
                "evidence of digital manipulation, face-swapping, or border blending."
            )
        elif f_label == "REAL" and s_label == "REAL_PHOTO":
            comp_title = "Authentic Photograph"
            comp_explanation = (
                "No facial manipulation was detected, and natural photographic camera sensor characteristics "
                "were verified."
            )
        elif f_label == "FAKE" and s_label == "AI_GENERATED":
            comp_title = "High-Risk Synthetic Media"
            comp_explanation = (
                "High-risk detection: Both facial manipulation artifacts and generative synthetic AI patterns were detected."
            )
        else:
            comp_title = f"{f_label} (Facial) / {s_label} (Synthetic)"
            comp_explanation = f"Facial: {f_label}. Synthetic: {s_label}."

        return jsonify({
            "success": True,
            "filename": original_name,
            "media_type": "image",
            # Backward-compatible top-level keys for existing tests
            "prediction": facial_pred["prediction"],
            "confidence": facial_pred["confidence"],
            "label": facial_pred["label"],
            "class_index": facial_pred["class_index"],
            "probabilities": facial_pred["probabilities"],
            "raw_logits": facial_pred.get("raw_logits"),
            "image_dimensions": facial_pred.get("image_dimensions"),
            "inference_time_ms": total_time_ms,
            "message": f"Dual-pillar analysis complete: {comp_title}.",
            # Dual-Pillars independent blocks
            "facial_analysis": {
                "model_name": "Facial Manipulation Detector (Celeb-DF ViT)",
                "prediction": facial_pred["prediction"],
                "confidence": facial_pred["confidence"],
                "label": facial_pred["label"],
                "probabilities": facial_pred["probabilities"],
                "status": "No facial boundary or swap artifacts detected" if f_label == "REAL" else "Facial manipulation / face-swap artifacts detected",
                "inference_time_ms": facial_pred.get("inference_time_ms")
            },
            "synthetic_analysis": {
                "model_name": "AI-Generated Image Detector (CIFAKE ViT)",
                "prediction": synthetic_pred["prediction"],
                "raw_prediction": synthetic_pred["raw_prediction"],
                "confidence": synthetic_pred["confidence"],
                "description": synthetic_pred["description"],
                "probabilities": synthetic_pred["probabilities"],
                "status": "Generative synthetic AI patterns detected" if s_label == "AI_GENERATED" else "Natural photographic camera sensor characteristics detected",
                "inference_time_ms": synthetic_pred.get("inference_time_ms")
            },
            "composite_verdict": {
                "title": comp_title,
                "explanation": comp_explanation
            }
        }), 200

    # -------------------------------------------------------------
    # Video Analysis via Video Service (Dense + 3 Keyframes)
    # -------------------------------------------------------------
    elif extension in VIDEO_EXTENSIONS:
        video_result = analyze_video(destination, sample_interval=0.5, num_synthetic_keyframes=3)

        if not video_result.get("success"):
            return jsonify({
                "success": False,
                "message": video_result.get("error", "Error during video analysis.")
            }), 500

        video_result["filename"] = original_name
        return jsonify(video_result), 200

    return jsonify({
        "success": False,
        "message": "Unsupported file format."
    }), 400


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "message": "The file exceeds the 50 MB upload limit."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)
