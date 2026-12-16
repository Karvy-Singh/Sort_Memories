from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request, render_template, redirect, url_for, flash
from werkzeug.utils import secure_filename
from flask_cors import CORS
import os
import shutil
import numpy as np
import face_recognition
from collections import Counter
from enrollment import enrollment_lock, load_enrollment

facerecog = Flask(__name__)
facerecog.secret_key = os.urandom(32)

MAX_UPLOAD_SIZE = int(os.environ.get("MAX_UPLOAD_SIZE", 10 * 1024 * 1024))
facerecog.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_SIZE

CORS(facerecog)

UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
UPLOAD_FOLDER_2 = os.path.join(os.getcwd(), 'uploads2')
SAVED_DATA_FOLDER = os.path.join(os.getcwd(), 'saved_data')
KNOWN_ENCODINGS_PATH = 'known_encodings.npy'
KNOWN_LABELS_PATH = 'known_labels.npy'

# Create folders if they don't exist
for folder in [UPLOAD_FOLDER, UPLOAD_FOLDER_2, SAVED_DATA_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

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

        # "xb" creates a new file and refuses to overwrite an existing one.
        with open(file_path, "xb") as destination:
            shutil.copyfileobj(file.stream, destination)

        return file_path

    except FileExistsError:
        return None

def read_references(files):
    faces, errors = [], []
    for photo, filename in files:
        try:
            image = face_recognition.load_image_file(photo.stream)
            locations = face_recognition.face_locations(image)
            if not locations:
                errors.append(f"{filename} — No face found. Choose a clear portrait.")
            elif len(locations) > 1:
                errors.append(f"{filename} — Multiple faces found. Crop to one person.")
            else:
                faces.append(face_recognition.face_encodings(image, locations)[0])
        except (OSError, ValueError, RuntimeError, IndexError):
            errors.append(f"{filename} — Could not read the face. Try another photo.")
    return faces, errors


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

    faces, errors = read_references(files)
    if not faces:
        raise ValueError(" ".join(errors) or "Choose at least one reference photo.")
    if action == "replace":
        if errors:
            raise ValueError("Existing references kept. " + " ".join(errors))
        data.clear_faces(person_id)
    person_id = data.add(person_id, name, faces)
    count = len(faces)
    unit = "photo" if count == 1 else "photos"
    message = f"Saved {count} {unit} for {data.display_names()[person_id]}."
    return " ".join([message, *errors])


@facerecog.route('/upload', methods=['GET', 'POST'])
def upload_file():
    person_id = request.args.get("person_id", type=int)
    action = request.form.get("action")
    validated_files = []
    if request.method == 'POST' and action not in ("import", "rename", "remove"):
        files = request.files.getlist('files[]')
        validated_files, error, status = validate_upload_batch(files, UPLOAD_FOLDER)
        if error:
            if not action:
                return jsonify({"error": error}), status
            flash(error)
            return redirect(url_for("upload_file", person_id=person_id))

    try:
        with enrollment_lock:
            data = load_enrollment(KNOWN_ENCODINGS_PATH, KNOWN_LABELS_PATH)
            if request.method == 'POST':
                message = update_enrollment(data, person_id, action, validated_files)
                data.save()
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

    return render_template(
        "face_detect.html", data=data, people=data.display_names(),
        counts=Counter(data.encoding_ids), selected=person_id,
    )


@facerecog.route('/recog', methods=['GET','POST'])
def facerecog_process():
    try:
        with enrollment_lock:
            data = load_enrollment(KNOWN_ENCODINGS_PATH, KNOWN_LABELS_PATH)
    except ValueError as error:
        flash(str(error))
        return render_template('face_recog.html'), 400

    people = data.display_names()
    if request.method == 'GET':
        return render_template('face_recog.html', people=people)

    files = request.files.getlist('files[]')
    validated_files, error, status = validate_upload_batch(files, UPLOAD_FOLDER_2)

    if error:
        return jsonify({"error": error}), status

    if not people:
        return jsonify({
            "error": "No known faces uploaded. Please upload reference images first."
        }), 400

    known_encodings = data.encodings
    known_labels = data.encoding_ids

    for f, filename in validated_files:
        file_path = save_upload(f, UPLOAD_FOLDER_2, filename)

        if file_path is None:
            return jsonify({"error": f"File '{filename}' already exists."
         }), 409

        if os.path.isfile(file_path):
            try:
                image = face_recognition.load_image_file(file_path)
                face_locations = face_recognition.face_locations(image)

                matched_labels = set()

                if len(face_locations) > 0:
                    face_enc = face_recognition.face_encodings(image, face_locations)

                    for face_encoding in face_enc:
                        # Compare against known encodings
                        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
                        distances = face_recognition.face_distance(known_encodings, face_encoding)

                        if True in matches:
                            best_match_index = np.argmin(distances)
                            # Check distance threshold for the best match
                            if distances[best_match_index] < 0.5:
                                person_id = known_labels[best_match_index]
                                matched_labels.add(person_id)
                                print(f"Match found for {filename}: {people[person_id]} (ID {person_id})")

                if matched_labels == set(known_labels):
                    saved_path = os.path.join(SAVED_DATA_FOLDER, filename)

                    if not os.path.exists(saved_path):
                        shutil.copy(file_path, saved_path)
                        print(f"Image saved: {filename}")
                    else:
                        print(f"Result already exists: {filename}")

            except Exception as e:
                print(f"Error processing file {file_path}: {e}")

    return redirect(url_for("facerecog_process"))

@facerecog.errorhandler(413)
def request_entity_too_large(error):
    max_size_mb = MAX_UPLOAD_SIZE / (1024 * 1024)

    return jsonify({
        "error": f"Upload too large. Maximum request size is {max_size_mb:g} MB."
    }), 413

if __name__ == '__main__':
    facerecog.run(debug=True)

