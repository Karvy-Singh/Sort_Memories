import os
import shutil
import tempfile
from base64 import b64encode
from collections import defaultdict
from filecmp import cmp
from io import BytesIO

import face_recognition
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
    """Give each group upload a private staging directory."""
    temp_root = get_setting('UPLOAD_TEMP_DIR') or get_setting('UPLOAD_FOLDER_2')
    os.makedirs(temp_root, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix='sort-memories-', dir=temp_root)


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


def unique_path(folder, filename):
    """Avoid overwriting an earlier result with the same file name."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(folder, filename)
    n = 1
    while os.path.exists(path):
        path = os.path.join(folder, f'{stem}_{n}{ext}')
        n += 1
    return path


def keep_result(path, saved_folder, filename):
    """Publish a complete result without replacing an existing photo."""
    stem, extension = os.path.splitext(filename)
    result_path = os.path.join(saved_folder, filename)
    suffix = 1

    # Stage the copy on the destination filesystem so linking is atomic.
    with tempfile.TemporaryDirectory(prefix='sort-memories-', dir=saved_folder) as folder:
        staged_path = shutil.copy(path, folder)
        while True:
            try:
                os.link(staged_path, result_path)
                return True
            except FileExistsError:
                try:
                    if not os.path.islink(result_path) and cmp(staged_path, result_path, shallow=False):
                        return False
                except FileNotFoundError:
                    # The gallery can clear results while a batch is running.
                    continue
                result_path = os.path.join(saved_folder, f'{stem}_{suffix}{extension}')
                suffix += 1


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


def get_result_images():
    """Return valid image filenames from the configured results directory."""
    allowed_extensions = {f'.{ext}' for ext in get_setting('ALLOWED_EXTENSIONS')}
    saved_folder = get_setting('SAVED_DATA_FOLDER')
    result_images = []

    if not os.path.isdir(saved_folder):
        return result_images

    for filename in os.listdir(saved_folder):
        file_path = os.path.join(saved_folder, filename)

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


def results():
    images = get_result_images()
    return render_template('results.html', images=images)


def get_safe_result_path(filename):
    """Validate that a result image exists inside the configured results directory."""
    if not filename or secure_filename(filename) != filename:
        return None

    allowed_extensions = {f'.{ext}' for ext in get_setting('ALLOWED_EXTENSIONS')}

    if os.path.splitext(filename)[1].lower() not in allowed_extensions:
        return None

    result_folder = os.path.realpath(get_setting('SAVED_DATA_FOLDER'))
    file_path = os.path.realpath(
        os.path.join(result_folder, filename)
    )

    # Ensure the resolved path stays inside saved_data.
    if os.path.commonpath([result_folder, file_path]) != result_folder:
        return None

    if not os.path.isfile(file_path):
        return None

    return file_path


def view_result_image(filename):
    if get_safe_result_path(filename) is None:
        abort(404)

    return send_from_directory(get_setting('SAVED_DATA_FOLDER'), filename)


def download_result_image(filename):
    if get_safe_result_path(filename) is None:
        abort(404)

    return send_from_directory(get_setting('SAVED_DATA_FOLDER'), filename, as_attachment=True)


def clear_results():
    """Remove matched images without deleting unrelated files."""
    saved_folder = get_setting('SAVED_DATA_FOLDER')
    if not os.path.isdir(saved_folder):
        return redirect(url_for('results'))

    allowed_extensions = {f'.{ext}' for ext in get_setting('ALLOWED_EXTENSIONS')}
    try:
        with os.scandir(saved_folder) as entries:
            for entry in entries:
                if (
                    entry.is_file(follow_symlinks=False)
                    and os.path.splitext(entry.name)[1].lower() in allowed_extensions
                ):
                    os.unlink(entry.path)

    except OSError as error:
        print(f"Error clearing results: {error}")

    return redirect(url_for('results'))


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

    if action in ("remove", "replace", "remove_photo") and request.form.get("confirm") != "yes":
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
    if action == "remove_photo":
        data.remove_reference(person_id, request.form.get("reference"))
        return "Reference photo removed."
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
    if request.method == 'POST' and action not in ("import", "rename", "remove", "remove_photo"):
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
                if action == "remove_photo":
                    return redirect(url_for("upload_file", person_id=person_id))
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
    for index, owner in enumerate(data.encoding_ids):
        preview = data.previews[index]
        references[owner].append({
            "image": b64encode(preview).decode("ascii") if preview else None,
            "key": data.reference_key(index) if owner == person_id else None,
        })
    return render_template(
        "face_detect.html", data=data, people=data.display_names(),
        references=references, selected=person_id,
    ), {"Cache-Control": "no-store"}

def match_faces(data, faces, selected, rule):
    tolerance = get_setting("MATCH_DISTANCE")
    margin = get_setting("FACE_MIN_MARGIN")
    found = set()
    ambiguous = False
    for face in faces:
        distances = face_recognition.face_distance(data.encodings, face)
        # Rank all people first so an unselected face cannot switch identities.
        best = {}
        for person, distance in zip(data.encoding_ids, distances, strict=True):
            if person not in best or distance < best[person]:
                best[person] = distance
        if not best:
            continue
        ranked = sorted(best, key=best.get)
        closest = ranked[0]
        if best[closest] >= tolerance:
            continue
        if len(ranked) > 1:
            gap = best[ranked[1]] - best[closest]
            if gap == 0 or gap < margin:
                ambiguous = True
                continue
        found.add(int(closest))

    matched = selected & found
    missing = selected - found
    passed = bool(matched) and (rule == "any" or not missing)
    if len(faces) == 0:
        reason = "No faces detected"
    elif not found:
        reason = "Ambiguous match" if ambiguous else "No known faces matched"
    elif passed:
        reason = "All selected people matched" if not missing else "At least one selected person matched"
    else:
        names = data.display_names()
        reason = "Missing " + ", ".join(names[i] for i in sorted(missing))
    return dict(passed=passed, matched=sorted(matched), missing=sorted(missing), reason=reason)


def facerecog_process():
    """Step 2: apply the selected matching rule to each group photo."""
    try:
        data = current_enrollment()
    except ValueError as error:
        if request.method == 'POST':
            return jsonify(error=str(error)), 400
        flash(str(error))
        return render_template('face_recog.html'), 400

    if request.method == 'GET':
        return render_template(
            'face_recog.html',
            people=data.display_names()
        )

    if not data.names:
        return jsonify(
            error='Add your people first.',
            next=url_for('upload_file'),
            next_label='Add people first'
        ), 409

    files = request.files.getlist('files[]')
    max_files = get_setting('MAX_FILES_PER_REQUEST')
    if len(files) > max_files:
        return jsonify(
            error=f'Upload at most {max_files} images at a time.'
        ), 400

    validated_files, error, status = validate_upload_batch(files)

    if error:
        return jsonify(error=error), status

    saved_folder = get_setting('SAVED_DATA_FOLDER')

    rule = request.form.get("rule", "all")
    if rule not in ("all", "any"):
        return jsonify(error="Choose all or any selected people."), 400

    # Older clients only sent files and expected all enrolled people.
    selected = set(data.names)
    if "rule" in request.form or "people" in request.form:
        try:
            selected = {int(value) for value in request.form.getlist("people")}
        except ValueError:
            return jsonify(error="Invalid person ID."), 400
        if not selected or not selected.issubset(data.names):
            return jsonify(error="Select at least one person from the current list."), 400

    results = []
    kept = 0

    try:
        os.makedirs(saved_folder, exist_ok=True)
        with create_temp_dir() as upload_folder:
            for upload, filename in validated_files:
                path = os.path.join(upload_folder, filename)
                try:
                    upload.save(path)
                    image = face_recognition.load_image_file(path)
                    locations = face_recognition.face_locations(image)
                    faces = face_recognition.face_encodings(image, locations) if locations else []
                    result = match_faces(data, faces, selected, rule)
                    if result["passed"]:
                        if not keep_result(path, saved_folder, filename):
                            result["reason"] += " (already in your kept photos)"
                        kept += 1
                    status = "saved" if result["passed"] else "no_match"
                    results.append({"name": filename, "status": status, **result})
                except Exception:
                    current_app.logger.exception("Could not process group image %s", filename)
                    results.append({
                        'name': filename,
                        'status': 'skipped',
                        'reason': 'Could not process this image'
                    })
    except OSError:
        current_app.logger.exception("Could not complete group upload")
        return jsonify(error="Could not process the group batch. Please try again."), 500

    return jsonify(
        saved=kept,
        total=len(validated_files),
        rule=rule,
        selected=sorted(selected),
        results=results,
        folder=os.path.basename(os.path.normpath(saved_folder))
    )

def too_large(_):
    return jsonify(error='Upload too large. Send fewer or smaller images.'), 413

def register_routes(app):
    """Attach application URL rules and error handlers."""
    app.add_url_rule('/', endpoint='index', view_func=index)
    app.add_url_rule('/saved/<filename>', endpoint='saved_file', view_func=saved_file)
    app.add_url_rule('/upload', endpoint='upload_file', view_func=upload_file, methods=['GET', 'POST'])
    app.add_url_rule('/recog', endpoint='facerecog_process', view_func=facerecog_process, methods=['GET', 'POST'])
    app.add_url_rule('/results', endpoint='results', view_func=results)
    app.add_url_rule('/results/image/<filename>', endpoint='view_result_image', view_func=view_result_image)
    app.add_url_rule('/results/download/<filename>', endpoint='download_result_image', view_func=download_result_image)
    app.add_url_rule('/results/clear', endpoint='clear_results', view_func=clear_results, methods=['POST'])
    app.register_error_handler(413, too_large)


def create_app(config_override=None):
    """Create and configure a Flask application instance."""
    app = Flask(__name__)
    app.config.from_mapping(load_config(config_override))
    # The enrollment page contains private reference photos.
    CORS(app, resources=[r"/", r"/recog", r"/saved/.*"])

    for key in ('UPLOAD_FOLDER', 'UPLOAD_FOLDER_2', 'SAVED_DATA_FOLDER'):
        os.makedirs(app.config[key], exist_ok=True)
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
