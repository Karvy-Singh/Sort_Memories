import os
import shutil
import tempfile

import face_recognition
import numpy as np

from flask import (Flask, abort, jsonify, request, render_template, redirect,
                   url_for, send_from_directory)
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

facerecog = Flask(__name__)
CORS(facerecog)

BASE_DIR = os.getcwd()
SAVED_DATA_FOLDER = os.path.join(BASE_DIR, 'saved_data')
KNOWN_ENCODINGS_PATH = os.path.join(BASE_DIR, 'known_encodings.npy')
KNOWN_LABELS_PATH = os.path.join(BASE_DIR, 'known_labels.npy')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
UPLOAD_FOLDER_2 = os.path.join(BASE_DIR, 'uploads2')

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
EXPECTED_FORMAT = {'jpg': 'JPEG', 'jpeg': 'JPEG', 'png': 'PNG'}
MAX_FILES_PER_REQUEST = 100
MAX_UPLOAD_SIZE = int(os.environ.get('MAX_UPLOAD_SIZE', 10 * 1024 * 1024))  # per image
facerecog.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # whole request

MATCH_DISTANCE = 0.5  # lower = stricter
MAX_DASHBOARD_PHOTOS = 12  # how many kept photos the dashboard shows

for folder in [UPLOAD_FOLDER, UPLOAD_FOLDER_2, SAVED_DATA_FOLDER]:
    os.makedirs(folder, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(file):
    """Check one upload (name, type, size, real image content).

    Returns (True, safe_filename) or (False, reason).
    """
    if not file or not file.filename:
        return False, 'No file selected.'

    filename = secure_filename(file.filename)
    if not filename:
        return False, 'Invalid filename.'

    extension = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    if extension not in ALLOWED_EXTENSIONS:
        return False, 'Only JPG, JPEG and PNG files are allowed!'

    try:
        file.stream.seek(0, os.SEEK_END)
        file_size = file.stream.tell()
        file.stream.seek(0)

        if file_size == 0:
            return False, 'The uploaded file is empty.'
        if file_size > MAX_UPLOAD_SIZE:
            return False, 'File exceeds the maximum allowed size.'

        image = Image.open(file.stream)
        if image.format != EXPECTED_FORMAT[extension]:
            return False, 'File content does not match its extension.'
        image.verify()

        file.stream.seek(0)
        image = Image.open(file.stream)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return False, 'Invalid or corrupted image.'
    finally:
        file.stream.seek(0)

    return True, filename

def validate_upload_batch(files, destination_folder):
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

        file_path = os.path.join(destination_folder, filename)
        if os.path.exists(file_path):
            return None, f"File '{filename}' already exists.", 409

        seen_filenames.add(filename)
        validated_files.append((f, filename))

    return validated_files, None, None


def save_upload(file, destination_folder, filename):
    file_path = os.path.join(destination_folder, filename)

    try:
        file.stream.seek(0)
        with open(file_path, "xb") as destination:
            shutil.copyfileobj(file.stream, destination)
        return file_path

    except FileExistsError:
        return None

def unique_path(folder, filename):
    """Avoid overwriting an earlier result with the same file name."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(folder, filename)
    n = 1
    while os.path.exists(path):
        path = os.path.join(folder, f'{stem}_{n}{ext}')
        n += 1
    return path


def save_to_temp(file_storage, tmp_dir):
    """Validate one upload and save it into tmp_dir.

    Returns (path, None) on success or (None, reason) on failure.
    """
    ok, result = validate_image(file_storage)
    if not ok:
        return None, result
    path = unique_path(tmp_dir, result)  # two files with one name in a batch can't clash
    file_storage.save(path)
    return path, None


def get_files():
    files = request.files.getlist('files[]')
    if not files or all(f.filename == '' for f in files):
        return None, (jsonify(error='Choose at least one image.'), 400)
    if len(files) > MAX_FILES_PER_REQUEST:
        return None, (jsonify(error=f'Upload at most {MAX_FILES_PER_REQUEST} images at a time.'), 400)
    return files, None


def people_registered():
    """How many people are saved (0 if setup has not been done yet)."""
    if not (os.path.exists(KNOWN_ENCODINGS_PATH) and os.path.exists(KNOWN_LABELS_PATH)):
        return 0
    try:
        return len(np.load(KNOWN_LABELS_PATH))
    except Exception:
        return 0


def saved_photos():
    """File names of sorted photos, newest first."""
    if not os.path.isdir(SAVED_DATA_FOLDER):
        return []
    names = [
        n for n in os.listdir(SAVED_DATA_FOLDER)
        if os.path.isfile(os.path.join(SAVED_DATA_FOLDER, n)) and allowed_file(n)
    ]
    names.sort(key=lambda n: os.path.getmtime(os.path.join(SAVED_DATA_FOLDER, n)), reverse=True)
    return names


def get_result_images():
    # Returns valid image filenames from the results directory.

    allowed_extensions = {'.jpg', '.jpeg', '.png'}
    result_images = []

    if not os.path.isdir(SAVED_DATA_FOLDER):
        return result_images

    for filename in os.listdir(SAVED_DATA_FOLDER):
        file_path = os.path.join(SAVED_DATA_FOLDER, filename)

        if not os.path.isfile(file_path) or os.path.islink(file_path):
            continue

        if os.path.splitext(filename)[1].lower() not in allowed_extensions:
            continue

        try:
            with Image.open(file_path) as image:
                image.verify()

            result_images.append(filename)

        except (UnidentifiedImageError, OSError, ValueError):
            continue

    return sorted(result_images, key=str.lower)

@facerecog.route('/results')
def results():
    images = get_result_images()
    return render_template('results.html', images=images)

def get_safe_result_path(filename):
#Validate that a result image exists inside saved_data.

    if not filename or secure_filename(filename) != filename:
        return None

    allowed_extensions = {'.jpg', '.jpeg', '.png'}

    if os.path.splitext(filename)[1].lower() not in allowed_extensions:
        return None

    result_folder = os.path.realpath(SAVED_DATA_FOLDER)
    file_path = os.path.realpath(
        os.path.join(result_folder, filename)
    )

    # Ensure the resolved path stays inside saved_data.
    if os.path.commonpath([result_folder, file_path]) != result_folder:
        return None

    if not os.path.isfile(file_path):
        return None

    return file_path


@facerecog.route('/results/image/<filename>')
def view_result_image(filename):
    if get_safe_result_path(filename) is None:
        abort(404)

    return send_from_directory(SAVED_DATA_FOLDER, filename)


@facerecog.route('/results/download/<filename>')
def download_result_image(filename):
    if get_safe_result_path(filename) is None:
        abort(404)

    return send_from_directory(SAVED_DATA_FOLDER, filename, as_attachment=True)

@facerecog.route('/results/clear', methods=['POST'])
def clear_results():
    #Remove matched images without deleting unrelated files.

    if not os.path.isdir(SAVED_DATA_FOLDER):
        return redirect(url_for('results'))

    try:
        with os.scandir(SAVED_DATA_FOLDER) as entries:
            for entry in entries:
                if (
                    entry.is_file(follow_symlinks=False)
                    and os.path.splitext(entry.name)[1].lower()
                    in {'.jpg', '.jpeg', '.png'}
                ):
                    os.unlink(entry.path)

    except OSError as error:
        print(f"Error clearing results: {error}")

    return redirect(url_for('results'))

@facerecog.route('/')
def index():
    registered_people = people_registered()
    photos = saved_photos()
    return render_template(
        'home.html',
        registered_people=registered_people,
        sorted_photos=len(photos),
        photos=photos[:MAX_DASHBOARD_PHOTOS],
        has_people=registered_people > 0
    )


@facerecog.route('/saved/<filename>')
def saved_file(filename):
    """Serve a kept photo so the dashboard can show it."""
    if not allowed_file(filename):
        abort(404)
    return send_from_directory(SAVED_DATA_FOLDER, filename)


@facerecog.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """Step 1: learn one face per uploaded sample photo."""
    if request.method == 'GET':
        return render_template('face_detect.html')

    files = request.files.getlist('files[]')

    validated_files, error, status = validate_upload_batch(
        files, UPLOAD_FOLDER
    )

    if error:
        return jsonify(error=error), status

    encodings, results = [], []

    for f, filename in validated_files:
        path = save_upload(f, UPLOAD_FOLDER, filename)

        if path is None:
            return jsonify(error=f"File '{filename}' already exists."), 409

        try:
            image = face_recognition.load_image_file(path)
            locations = face_recognition.face_locations(image)

            if not locations:
                results.append({
                    'name': filename,
                    'status': 'skipped',
                    'reason': 'No face found'
                })
                continue

            largest = max(
                locations,
                key=lambda l: (l[2] - l[0]) * (l[1] - l[3])
            )

            encodings.append(
                face_recognition.face_encodings(image, [largest])[0]
            )

            results.append({
                'name': filename,
                'status': 'ok',
                'reason': 'Used the largest face' if len(locations) > 1 else None
            })

        except Exception as e:
            print(f'Error processing {filename}: {e}')
            results.append({
                'name': filename,
                'status': 'skipped',
                'reason': 'Could not process this image'
            })

    if not encodings:
        return jsonify(
            error='No faces found in the uploaded images.',
            results=results
        ), 422

    np.save(KNOWN_ENCODINGS_PATH, np.array(encodings))
    np.save(KNOWN_LABELS_PATH, np.arange(1, len(encodings) + 1))

    return jsonify(
        saved=len(encodings),
        results=results,
        next=url_for('facerecog_process'),
        next_label='Continue to sort photos'
    )

@facerecog.route('/recog', methods=['GET', 'POST'])
def facerecog_process():
    """Step 2: keep group photos that contain every known person."""
    if request.method == 'GET':
        has_people = people_registered() > 0
        return render_template('face_recog.html', has_people=has_people)

    if people_registered() == 0:
        return jsonify(
            error='Add your people first.',
            next=url_for('upload_file'),
            next_label='Add people first'
        ), 409

    files = request.files.getlist('files[]')

    if len(files) > MAX_FILES_PER_REQUEST:
        return jsonify(
            error=f'Upload at most {MAX_FILES_PER_REQUEST} images at a time.'
        ), 400

    validated_files, error, status = validate_upload_batch(
        files, UPLOAD_FOLDER_2
    )

    if error:
        return jsonify(error=error), status

    known_encodings = np.load(KNOWN_ENCODINGS_PATH)
    known_labels = set(int(x) for x in np.load(KNOWN_LABELS_PATH))

    results = []
    kept = 0

    for f, filename in validated_files:
        path = save_upload(f, UPLOAD_FOLDER_2, filename)

        if path is None:
            return jsonify(
                error=f"File '{filename}' already exists."
            ), 409

        try:
            image = face_recognition.load_image_file(path)
            locations = face_recognition.face_locations(image)

            if not locations:
                results.append({
                    'name': filename,
                    'status': 'no_match',
                    'reason': 'No faces found'
                })
                continue

            matched = set()

            for enc in face_recognition.face_encodings(image, locations):
                distances = face_recognition.face_distance(
                    known_encodings, enc
                )
                best = int(np.argmin(distances))

                if distances[best] < MATCH_DISTANCE:
                    matched.add(best + 1)

            if matched == known_labels:
                existing = os.path.join(SAVED_DATA_FOLDER, filename)

                if (
                    os.path.isfile(existing)
                    and os.path.getsize(existing) == os.path.getsize(path)
                ):
                    note = 'Already in your kept photos'
                else:
                    shutil.copy(
                        path,
                        unique_path(SAVED_DATA_FOLDER, filename)
                    )
                    note = None

                kept += 1
                results.append({
                    'name': filename,
                    'status': 'saved',
                    'reason': note
                })
            else:
                results.append({
                    'name': filename,
                    'status': 'no_match',
                    'reason': f'Found {len(matched)} of {len(known_labels)} people'
                })

        except Exception as e:
            print(f'Error processing {filename}: {e}')
            results.append({
                'name': filename,
                'status': 'skipped',
                'reason': 'Could not process this image'
            })

    return jsonify(
        saved=kept,
        total=len(validated_files),
        results=results,
        folder='saved_data'
    )

@facerecog.errorhandler(413)
def too_large(_):
    return jsonify(error='Upload too large. Send fewer or smaller images.'), 413

if __name__ == '__main__':
    facerecog.run(debug=True)
