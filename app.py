from __future__ import annotations

from io import BytesIO
import zipfile
import uuid
from pathlib import Path
from typing import cast

from flask import Flask, abort, flash, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from ai_engine import ProjectMode, UpscaleMode, is_supported_image, process_image

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
ALLOWED_MODES = {"general", "portrait", "anime"}
ALLOWED_SCALES = {4, 9, 12, 16}

app = Flask(__name__)
app.config["SECRET_KEY"] = "y-image-studio-dev"
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["RESULT_FOLDER"] = str(RESULT_FOLDER)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


def _save_upload(file_storage) -> Path:
    original_name = secure_filename(file_storage.filename or "")
    if not original_name:
        raise ValueError("Each uploaded file must have a valid filename.")
    if not is_supported_image(original_name):
        raise ValueError(f"Unsupported file type: {original_name}")

    unique_name = f"{uuid.uuid4().hex}_{original_name}"
    destination = UPLOAD_FOLDER / unique_name
    file_storage.save(destination)
    return destination


@app.route("/", methods=["GET", "POST"])
def index():
    results: list[dict[str, str]] = []
    batch_files: list[str] = []
    mode = "general"
    scale = 4

    if request.method == "POST":
        mode = request.form.get("mode", "general").strip().lower()
        if mode not in ALLOWED_MODES:
            flash("Please choose a valid processing mode.", "danger")
            return render_template("index.html", results=results, mode="general", scale=4)

        try:
            scale = int(request.form.get("scale", 4))
            if scale not in ALLOWED_SCALES:
                scale = 4
        except (ValueError, TypeError):
            scale = 4

        files = request.files.getlist("images")
        files = [file_storage for file_storage in files if file_storage and file_storage.filename]
        if not files:
            flash("Choose one or more image files to process.", "warning")
            return render_template("index.html", results=results, mode=mode, scale=scale)

        for file_storage in files:
            try:
                upload_path = _save_upload(file_storage)
                result_name = f"result_{uuid.uuid4().hex}_{upload_path.name}"
                result_path = RESULT_FOLDER / result_name
                process_image(
                    upload_path,
                    result_path,
                    mode=cast(ProjectMode, mode),
                    scale=cast(UpscaleMode, scale),
                )
                batch_files.append(result_name)
                results.append(
                    {
                        "name": upload_path.name,
                        "result_file": result_name,
                        "result_url": url_for("static", filename=f"results/{result_name}"),
                        "input_url": url_for("static", filename=f"uploads/{upload_path.name}"),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI for a local desktop workflow
                flash(f"{file_storage.filename}: {exc}", "danger")

        if results:
            flash(f"Processed {len(results)} image(s) successfully at {scale}x scale.", "success")

    return render_template("index.html", results=results, mode=mode, scale=scale, batch_files=batch_files)


@app.route("/download-batch", methods=["GET"])
def download_batch():
    requested_files = request.args.getlist("file")
    if not requested_files:
        abort(400, description="No output files selected.")

    safe_files: list[Path] = []
    for file_name in requested_files:
        safe_name = secure_filename(Path(file_name).name)
        if not safe_name:
            continue
        file_path = RESULT_FOLDER / safe_name
        if file_path.exists() and file_path.is_file():
            safe_files.append(file_path)

    if not safe_files:
        abort(404, description="No valid output files found.")

    archive_buffer = BytesIO()
    with zipfile.ZipFile(archive_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in safe_files:
            archive.write(file_path, arcname=file_path.name)
    archive_buffer.seek(0)

    return send_file(
        archive_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name="y-image-results.zip",
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
