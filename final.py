from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from flask_cors import CORS
import os
import shutil
from tempfile import TemporaryDirectory
import numpy as np
import face_recognition

facerecog = Flask(__name__)

MAX_UPLOAD_SIZE = int(os.environ.get("MAX_UPLOAD_SIZE", 10 * 1024 * 1024))
facerecog.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_SIZE

CORS(facerecog)

SAVED_DATA_FOLDER = os.path.join(os.getcwd(), 'saved_data')
KNOWN_ENCODINGS_PATH = 'known_encodings.npy'
KNOWN_LABELS_PATH = 'known_labels.npy'

ALLOWED_EXTENSIONS = {'jpg','jpeg','png'}

def validate_image(file):
    if not file or not file.filename:
        return False, "No file selected."

    filename = secure_filename(file.filename)

    if not filename:
        return False, "Invalid filename."

    extension = filename.rsplit('.',1)[-1].lower() if '.' in filename else ''

    if extension not in ALLOWED_EXTENSIONS:
        return False, "Only JPG, JPEG and PNG files are allowed!"

    try:
        file.stream.seek(0, os.SEEK_END)
        file_size = file.stream.tell()
        file.stream.seek(0)

        if file_size == 0:
            return False, "The uploaded file is empty."

        if file_size > MAX_UPLOAD_SIZE:
            return False, "File exceeds the maximum allowed size."

        image = Image.open(file.stream)

        expected_format = {
            'jpg': 'JPEG',
            'jpeg': 'JPEG',
            'png': 'PNG'
        }
        if image.format != expected_format[extension]:
            return False, "File content does not match its extension."

        image.verify()

        file.stream.seek(0)
        image = Image.open(file.stream)
        image.load()

    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Invalid or corrupted image."

    finally:
        file.stream.seek(0)

    return True, filename

def validate_upload_batch(files):
    if not files or all(not f.filename for f in files):
        return None, "No files selected.", 400

    validated_files = []
    seen_filenames = set()

    for f in files:
        is_valid, result = validate_image(f)

        if not is_valid:
            return None, result, 400

        filename = result

        if filename in seen_filenames:
            return None, "Duplicate filenames detected.", 409

        seen_filenames.add(filename)
        validated_files.append((f, filename))

    return validated_files, None, None

def save_upload(file, destination_folder, filename):
    file_path = os.path.join(destination_folder, filename)

    try:
        file.stream.seek(0)

        # "xb" creates a new file and refuses to overwrite an existing one.
        with open(file_path, "xb") as destination:
            shutil.copyfileobj(file.stream, destination)

        return file_path

    except FileExistsError:
        return None

@facerecog.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'GET':
        return render_template('face_detect.html')

    files, error, status = validate_upload_batch(request.files.getlist('files[]'))
    if error:
        return jsonify(error=error), status

    features = []
    failed = []
    try:
        with TemporaryDirectory(prefix='sort-memories-reference-') as folder:
            for upload, filename in files:
                try:
                    path = save_upload(upload, folder, filename)
                    image = face_recognition.load_image_file(path)
                    locations = face_recognition.face_locations(image)
                    if not locations:
                        failed.append(filename)
                        continue
                    largest = max(locations, key=lambda box: (box[2] - box[0]) * (box[1] - box[3]))
                    features.append(face_recognition.face_encodings(image, [largest])[0])
                except Exception:
                    facerecog.logger.exception("Could not process reference image %s", filename)
                    failed.append(filename)
        if features:
            np.save(KNOWN_ENCODINGS_PATH, features)
            np.save(KNOWN_LABELS_PATH, range(1, len(features) + 1))
    except Exception:
        facerecog.logger.exception("Could not complete reference upload")
        return jsonify(error="Could not save the reference batch. Please try again."), 500

    if not features:
        return jsonify(error="No reference faces could be prepared: " + ", ".join(failed)), 422

    message = f"Prepared {len(features)} reference image(s)."
    if failed:
        message += " Could not use: " + ", ".join(failed) + "."
    return jsonify(message=message, next_url=url_for("facerecog_process"))


@facerecog.route('/recog', methods=['GET', 'POST'])
def facerecog_process():
    if request.method == 'GET':
        return render_template('face_recog.html')

    files, error, status = validate_upload_batch(request.files.getlist('files[]'))
    if error:
        return jsonify(error=error), status

    if not os.path.exists(KNOWN_ENCODINGS_PATH) or not os.path.exists(KNOWN_LABELS_PATH):
        return jsonify(error="No known faces uploaded. Please upload reference images first."), 400

    saved = 0
    skipped = 0
    failed = []
    try:
        known_encodings = np.load(KNOWN_ENCODINGS_PATH, allow_pickle=True)
        known_labels = np.load(KNOWN_LABELS_PATH, allow_pickle=True)
        os.makedirs(SAVED_DATA_FOLDER, exist_ok=True)
        with TemporaryDirectory(prefix='sort-memories-group-', dir=SAVED_DATA_FOLDER) as folder:
            for upload, filename in files:
                try:
                    path = save_upload(upload, folder, filename)
                    image = face_recognition.load_image_file(path)
                    locations = face_recognition.face_locations(image)
                    if not locations:
                        continue
                    matched = 0
                    for encoding in face_recognition.face_encodings(image, locations):
                        matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=0.6)
                        distances = face_recognition.face_distance(known_encodings, encoding)
                        if any(matches) and min(distances) < 0.5:
                            matched += 1

                    if set(range(1, matched + 1)) == set(known_labels):
                        result = os.path.join(SAVED_DATA_FOLDER, filename)
                        try:
                            os.link(path, result)
                        except FileExistsError:
                            skipped += 1
                        else:
                            saved += 1
                except Exception:
                    facerecog.logger.exception("Could not process group image %s", filename)
                    failed.append(filename)
    except Exception:
        facerecog.logger.exception("Could not complete group upload")
        return jsonify(error="Could not process the group batch. Please try again."), 500

    if len(failed) == len(files):
        return jsonify(error="Could not process: " + ", ".join(failed) + "."), 422

    message = f"Saved {saved} matching photo(s)."
    if skipped:
        message += f" Kept {skipped} existing result(s) with the same name."
    if failed:
        message += " Could not process: " + ", ".join(failed) + "."
    return jsonify(message=message)


@facerecog.errorhandler(413)
def request_entity_too_large(error):
    max_size_mb = MAX_UPLOAD_SIZE / (1024 * 1024)

    return jsonify({
        "error": f"Upload too large. Maximum request size is {max_size_mb:g} MB."
    }), 413

if __name__ == '__main__':
    facerecog.run(debug=True)

