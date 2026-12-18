import os
import shutil
import tempfile
from base64 import b64encode
from collections import defaultdict
from io import BytesIO

import face_recognition
import numpy as np
from flask import (Flask, abort, current_app, flash, has_app_context, jsonify,
                   redirect, render_template, request, send_from_directory,
                   url_for)
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

from config import EXPECTED_FORMAT, load_config
from enrollment import enrollment_lock, load_enrollment


def get_setting(key):
    """Read a runtime setting from the active Flask app config."""
    if has_app_context():
        return current_app.config[key]
    return facerecog.config[key]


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
        return None, 'Choose at least one image.'
    max_files = get_setting('MAX_FILES_PER_REQUEST')
    if len(files) > max_files:
        return None, f'Upload at most {max_files} images at a time.'
    return files, None


def current_enrollment():
    with enrollment_lock:
        return load_enrollment(
            get_setting('KNOWN_ENCODINGS_PATH'),
            get_setting('KNOWN_LABELS_PATH'),
            archive_path=get_setting('ENROLLMENT_ARCHIVE_PATH'),
        )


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
    try:
        registered_people = len(current_enrollment().names)
    except ValueError as error:
        flash(str(error))
        registered_people = 0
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


def reference_preview(photo):
    with Image.open(photo.stream) as image:
        image.thumbnail((240, 240))
        buffer = BytesIO()
        ImageOps.exif_transpose(image).convert("RGB").save(buffer, "JPEG", quality=85)
        return buffer.getvalue()


def read_references(files):
    faces, previews, errors = [], [], []
    for photo in files:
        valid, result = validate_image(photo)
        if not valid:
            errors.append(f"{secure_filename(photo.filename or '') or '(unnamed)'} — {result}")
            continue
        filename = result
        try:
            image = face_recognition.load_image_file(photo.stream)
            locations = face_recognition.face_locations(image)
            if not locations:
                errors.append(f"{filename} — No face found. Choose a clear portrait.")
            elif len(locations) > 1:
                errors.append(f"{filename} — Multiple faces found. Crop to one person.")
            else:
                encoding = face_recognition.face_encodings(image, locations)[0]
                previews.append(reference_preview(photo))
                faces.append(encoding)
        except (OSError, ValueError, RuntimeError, IndexError):
            errors.append(f"{filename} — Could not read the face. Try another photo.")
    return faces, previews, errors


def update_enrollment(data, person_id, action, files):
    if data.legacy:
        if action != "import":
            raise ValueError("Import the existing references first.")
        return "References imported. You can now rename each person."

    if action in ("remove", "replace") and request.form.get("confirm") != "yes":
        raise ValueError("Confirm removal or replacement first.")

    name = request.form.get("name", "").strip()
    if action in ("create", "rename") and not name:
        raise ValueError("Enter a name.")
    if action == "create" and person_id is not None:
        raise ValueError("Select New person first.")
    if action != "create" and person_id not in data.names:
        raise ValueError("Select an enrolled person.")

    if action == "rename":
        data.names[person_id] = name
        return "Name updated."
    if action == "remove":
        data.clear_faces(person_id)
        del data.names[person_id]
        return "Person and references removed."
    if action not in ("create", "add", "replace"):
        raise ValueError("Choose an enrollment action.")

    faces, previews, errors = read_references(files)
    if not faces:
        raise ValueError(" ".join(errors) or "Choose at least one reference photo.")
    if action == "replace":
        if errors:
            raise ValueError("Existing references kept. " + " ".join(errors))
        data.clear_faces(person_id)
    person_id = data.add(person_id, name, faces, previews)
    count = len(faces)
    unit = "photo" if count == 1 else "photos"
    message = f"Saved {count} {unit} for {data.display_names()[person_id]}."
    return " ".join([message, *errors])


def upload_file():
    person_id = request.args.get("person_id", type=int)
    action = request.form.get("action")
    files = []
    if request.method == 'POST' and action not in ("import", "rename", "remove"):
        files, error = get_files()
        if error:
            flash(error)
            return redirect(url_for("upload_file", person_id=person_id))

    archive_path = get_setting('ENROLLMENT_ARCHIVE_PATH')
    try:
        with enrollment_lock:
            data = load_enrollment(
                get_setting('KNOWN_ENCODINGS_PATH'),
                get_setting('KNOWN_LABELS_PATH'),
                archive_path=archive_path,
            )
            if request.method == 'POST':
                message = update_enrollment(data, person_id, action, files)
                data.save(archive_path)
                flash(message)
                return redirect(url_for("upload_file"))
    except ValueError as error:
        flash(str(error))
        if request.method == 'GET':
            return render_template("face_detect.html"), 400
        return redirect(url_for("upload_file", person_id=person_id))
    except OSError:
        flash("Could not save. Please retry.")
        return redirect(url_for("upload_file", person_id=person_id))

    references = defaultdict(list)
    for owner, preview in zip(data.encoding_ids, data.previews, strict=True):
        references[owner].append(b64encode(preview).decode("ascii") if preview else None)
    return render_template(
        "face_detect.html", data=data, people=data.display_names(),
        references=references, selected=person_id,
    ), {"Cache-Control": "no-store"}


def facerecog_process():
    """Step 2: keep group photos that contain every known person."""
    try:
        data = current_enrollment()
    except ValueError as error:
        if request.method == 'POST':
            return jsonify(error=str(error)), 400
        flash(str(error))
        return render_template('face_recog.html'), 400

    if request.method == 'GET':
        return render_template('face_recog.html', people=data.display_names())

    if not data.names:
        return jsonify(error='Add your people first.', next=url_for('upload_file'),
                       next_label='Add people first'), 409

    files, err = get_files()
    if err:
        return jsonify(error=err), 400

    known_labels = set(data.names)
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
                    distances = face_recognition.face_distance(data.encodings, enc)
                    best = int(np.argmin(distances))
                    if distances[best] < match_distance:
                        matched.add(data.encoding_ids[best])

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
    # The enrollment page contains private reference photos.
    CORS(app, resources=[r"/", r"/recog", r"/saved/.*"])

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
