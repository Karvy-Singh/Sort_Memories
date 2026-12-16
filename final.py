import os
import shutil
import tempfile

import face_recognition
import numpy as np
from flask import (Flask, abort, current_app, has_app_context, jsonify,
                   render_template, request, send_from_directory, url_for)
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from config import EXPECTED_FORMAT, load_config


def get_setting(key):
    """Read a runtime setting from the active Flask app config."""
    if has_app_context():
        return current_app.config[key]
    return facerecog.config[key]


def ensure_parent_dir(path):
    """Ensure the parent directory of a configured file path exists."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def create_temp_dir():
    """Create a temporary directory under the configured UPLOAD_TEMP_DIR if set."""
    temp_root = get_setting('UPLOAD_TEMP_DIR')
    if temp_root:
        os.makedirs(temp_root, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=temp_root)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in get_setting('ALLOWED_EXTENSIONS')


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
    if extension not in get_setting('ALLOWED_EXTENSIONS'):
        return False, 'Only JPG, JPEG and PNG files are allowed!'

    try:
        file.stream.seek(0, os.SEEK_END)
        file_size = file.stream.tell()
        file.stream.seek(0)

        if file_size == 0:
            return False, 'The uploaded file is empty.'
        if file_size > get_setting('MAX_UPLOAD_SIZE'):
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
    max_files = get_setting('MAX_FILES_PER_REQUEST')
    if len(files) > max_files:
        return None, (jsonify(error=f'Upload at most {max_files} images at a time.'), 400)
    return files, None


def people_registered():
    """How many people are saved (0 if setup has not been done yet)."""
    encodings_path = get_setting('KNOWN_ENCODINGS_PATH')
    labels_path = get_setting('KNOWN_LABELS_PATH')
    if not (os.path.exists(encodings_path) and os.path.exists(labels_path)):
        return 0
    try:
        return len(np.load(labels_path))
    except Exception:
        return 0


def saved_photos():
    """File names of sorted photos, newest first."""
    saved_folder = get_setting('SAVED_DATA_FOLDER')
    if not os.path.isdir(saved_folder):
        return []
    names = [
        n for n in os.listdir(saved_folder)
        if os.path.isfile(os.path.join(saved_folder, n)) and allowed_file(n)
    ]
    names.sort(key=lambda n: os.path.getmtime(os.path.join(saved_folder, n)), reverse=True)
    return names


def index():
    registered_people = people_registered()
    photos = saved_photos()
    return render_template(
        'home.html',
        registered_people=registered_people,
        sorted_photos=len(photos),
        photos=photos[:get_setting('MAX_DASHBOARD_PHOTOS')],
        has_people=registered_people > 0
    )


def saved_file(filename):
    """Serve a kept photo so the dashboard can show it."""
    if not allowed_file(filename):
        abort(404)
    return send_from_directory(get_setting('SAVED_DATA_FOLDER'), filename)


def upload_file():
    """Step 1: learn one face per uploaded sample photo."""
    if request.method == 'GET':
        return render_template('face_detect.html')
    files, err = get_files()
    if err:
        return err
    encodings, results = [], []
    with create_temp_dir() as tmp_dir:
        for f in files:
            name = secure_filename(f.filename or '') or '(unnamed)'
            path, reason = save_to_temp(f, tmp_dir)
            if reason:
                results.append({'name': name, 'status': 'skipped', 'reason': reason})
                continue
            try:
                image = face_recognition.load_image_file(path)
                locations = face_recognition.face_locations(image)
                if not locations:
                    results.append({'name': name, 'status': 'skipped', 'reason': 'No face found'})
                    continue
                # Use the largest face by area
                largest = max(locations, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
                encodings.append(face_recognition.face_encodings(image, [largest])[0])
                note = 'Used the largest face' if len(locations) > 1 else None
                results.append({'name': name, 'status': 'ok', 'reason': note})
            except Exception as e:
                print(f'Error processing {name}: {e}')
                results.append({'name': name, 'status': 'skipped', 'reason': 'Could not process this image'})

    if not encodings:
        # Keep any previously saved people instead of overwriting them with nothing.
        return jsonify(error='No faces found in the uploaded images.', results=results), 422

    encodings_path = get_setting('KNOWN_ENCODINGS_PATH')
    labels_path = get_setting('KNOWN_LABELS_PATH')
    ensure_parent_dir(encodings_path)
    ensure_parent_dir(labels_path)
    np.save(encodings_path, np.array(encodings))
    np.save(labels_path, np.arange(1, len(encodings) + 1))
    return jsonify(saved=len(encodings), results=results,
                   next=url_for('facerecog_process'), next_label='Continue to sort photos')


def facerecog_process():
    """Step 2: keep group photos that contain every known person."""
    if request.method == 'GET':
        has_people = people_registered() > 0
        return render_template('face_recog.html', has_people=has_people)

    if people_registered() == 0:
        return jsonify(error='Add your people first.', next=url_for('upload_file'),
                       next_label='Add people first'), 409

    files, err = get_files()
    if err:
        return err

    known_encodings = np.load(get_setting('KNOWN_ENCODINGS_PATH'))
    known_labels = set(int(x) for x in np.load(get_setting('KNOWN_LABELS_PATH')))
    match_distance = get_setting('MATCH_DISTANCE')
    saved_folder = get_setting('SAVED_DATA_FOLDER')
    os.makedirs(saved_folder, exist_ok=True)

    results, kept = [], 0
    with create_temp_dir() as tmp_dir:
        for f in files:
            name = secure_filename(f.filename or '') or '(unnamed)'
            path, reason = save_to_temp(f, tmp_dir)
            if reason:
                results.append({'name': name, 'status': 'skipped', 'reason': reason})
                continue
            try:
                image = face_recognition.load_image_file(path)
                locations = face_recognition.face_locations(image)
                if not locations:
                    results.append({'name': name, 'status': 'no_match', 'reason': 'No faces found'})
                    continue

                matched = set()
                for enc in face_recognition.face_encodings(image, locations):
                    distances = face_recognition.face_distance(known_encodings, enc)
                    best = int(np.argmin(distances))
                    if distances[best] < match_distance:
                        matched.add(best + 1)  # labels are 1-based

                if matched == known_labels:
                    existing = os.path.join(saved_folder, name)
                    if os.path.isfile(existing) and os.path.getsize(existing) == os.path.getsize(path):
                        # Same photo sorted again: don't pile up copies.
                        note = 'Already in your kept photos'
                    else:
                        shutil.copy(path, unique_path(saved_folder, name))
                        note = None
                    kept += 1
                    results.append({'name': name, 'status': 'saved', 'reason': note})
                else:
                    reason = f'Found {len(matched)} of {len(known_labels)} people'
                    results.append({'name': name, 'status': 'no_match', 'reason': reason})
            except Exception as e:
                print(f'Error processing {name}: {e}')
                results.append({'name': name, 'status': 'skipped', 'reason': 'Could not process this image'})

    return jsonify(saved=kept, total=len(files), results=results,
                   folder=os.path.basename(os.path.normpath(saved_folder)),
                   next=url_for('index'), next_label='See your kept photos')


def too_large(_):
    return jsonify(error='Upload is too large. Send fewer or smaller images.'), 413


def register_routes(app):
    """Attach application URL rules and error handlers."""
    app.add_url_rule('/', endpoint='index', view_func=index)
    app.add_url_rule('/saved/<filename>', endpoint='saved_file', view_func=saved_file)
    app.add_url_rule('/upload', endpoint='upload_file', view_func=upload_file, methods=['GET', 'POST'])
    app.add_url_rule('/recog', endpoint='facerecog_process', view_func=facerecog_process, methods=['GET', 'POST'])
    app.register_error_handler(413, too_large)


def create_app(config_override=None):
    """Create and configure a Flask application instance."""
    app = Flask(__name__)
    app.config.from_mapping(load_config(config_override))
    CORS(app)

    os.makedirs(app.config['SAVED_DATA_FOLDER'], exist_ok=True)
    if app.config['UPLOAD_TEMP_DIR']:
        os.makedirs(app.config['UPLOAD_TEMP_DIR'], exist_ok=True)

    register_routes(app)
    return app


facerecog = create_app()


if __name__ == '__main__':
    facerecog.run(
        host=facerecog.config['HOST'],
        port=facerecog.config['PORT'],
        debug=facerecog.config['DEBUG'],
    )
