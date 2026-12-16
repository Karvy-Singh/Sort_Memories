import os
import shutil
import tempfile

import face_recognition
import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename

facerecog = Flask(__name__)
CORS(facerecog)

BASE_DIR = os.getcwd()
SAVED_DATA_FOLDER = os.path.join(BASE_DIR, 'saved_data')
KNOWN_ENCODINGS_PATH = os.path.join(BASE_DIR, 'known_encodings.npy')
KNOWN_LABELS_PATH = os.path.join(BASE_DIR, 'known_labels.npy')

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
MAX_FILES_PER_REQUEST = 100
facerecog.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  

MATCH_DISTANCE = 0.5  # lower = stricter

os.makedirs(SAVED_DATA_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def save_to_temp(file_storage, tmp_dir):
    """Validate one upload and save it into tmp_dir.

    Returns (path, None) on success or (None, reason) on failure.
    """
    name = secure_filename(file_storage.filename or '')
    if not name:
        return None, 'Missing file name'
    if not allowed_file(name):
        return None, 'Unsupported type. Use JPG or PNG'
    path = os.path.join(tmp_dir, name)
    file_storage.save(path)
    try:
        face_recognition.load_image_file(path)  # fails if it is not a real image
    except Exception:
        return None, 'File is not a readable image'
    return path, None


def unique_path(folder, filename):
    """Avoid overwriting an earlier result with the same file name."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(folder, filename)
    n = 1
    while os.path.exists(path):
        path = os.path.join(folder, f'{stem}_{n}{ext}')
        n += 1
    return path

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


@facerecog.route('/')
def index():
    registered_people = people_registered()
    return render_template(
        'home.html',
        registered_people=registered_people,
        sorted_photos=len(saved_photos()),
        has_people=registered_people > 0
    )

@facerecog.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """Step 1: learn one face per uploaded sample photo."""
    if request.method == 'GET':
        return render_template('face_detect.html')
    files, err = get_files()
    if err:
        return err
    encodings, results = [], []
    with tempfile.TemporaryDirectory() as tmp_dir:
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

    np.save(KNOWN_ENCODINGS_PATH, np.array(encodings))
    np.save(KNOWN_LABELS_PATH, np.arange(1, len(encodings) + 1))
    return jsonify(saved=len(encodings), results=results,
                   next=url_for('facerecog_process'), next_label='Continue to sort photos')


@facerecog.route('/recog', methods=['GET', 'POST'])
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

    known_encodings = np.load(KNOWN_ENCODINGS_PATH)
    known_labels = set(int(x) for x in np.load(KNOWN_LABELS_PATH))

    results, kept = [], 0
    with tempfile.TemporaryDirectory() as tmp_dir:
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
                    if distances[best] < MATCH_DISTANCE:
                        matched.add(best + 1)  # labels are 1-based

                if matched == known_labels:
                    shutil.copy(path, unique_path(SAVED_DATA_FOLDER, name))
                    kept += 1
                    results.append({'name': name, 'status': 'saved', 'reason': None})
                else:
                    reason = f'Found {len(matched)} of {len(known_labels)} people'
                    results.append({'name': name, 'status': 'no_match', 'reason': reason})
            except Exception as e:
                print(f'Error processing {name}: {e}')
                results.append({'name': name, 'status': 'skipped', 'reason': 'Could not process this image'})

    return jsonify(saved=kept, total=len(files), results=results, folder='saved_data')


@facerecog.errorhandler(413)
def too_large(_):
    return jsonify(error='Upload is too large. Send fewer or smaller images.'), 413


if __name__ == '__main__':
    facerecog.run(debug=True)
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from flask_cors import CORS
import os
import shutil
import numpy as np
import face_recognition

facerecog = Flask(__name__)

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

@facerecog.route('/upload', methods=['GET','POST'])
def upload_file():
    if request.method == 'GET':
        return render_template('face_detect.html')

    files = request.files.getlist('files[]')
    validated_files, error, status = validate_upload_batch(files, UPLOAD_FOLDER)

    if error:
        return jsonify({"error": error}), status

    features = []
    labels = []
    label_count = 0

    print("encoding faces from 'uploads' folder")

    for f, filename in validated_files:
        file_path = save_upload(f, UPLOAD_FOLDER, filename)

        if file_path is None:
           return jsonify({"error": f"File '{filename}' already exists."
        }), 409

        image = face_recognition.load_image_file(file_path)
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) > 0:
                # Pick largest face by area
                face_locations = sorted(face_locations, key=lambda loc: (loc[2]-loc[0])*(loc[1]-loc[3]), reverse=True)
                top, right, bottom, left = face_locations[0]
                face_encoding = face_recognition.face_encodings(image, [face_locations[0]])[0]

                features.append(face_encoding)
                label_count += 1
                labels.append(label_count)

    if len(features) > 0:
        np.save(KNOWN_ENCODINGS_PATH, features)
        np.save(KNOWN_LABELS_PATH, labels)
        print(f"Saved {len(features)} face encodings.")
    else:
        print("No faces found in the 'uploads' folder.")

    shutil.rmtree(UPLOAD_FOLDER)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    return redirect(url_for("facerecog_process"))

@facerecog.route('/recog', methods=['GET','POST'])
def facerecog_process():
    if request.method == 'GET':
        return render_template('face_recog.html')

    files = request.files.getlist('files[]')
    validated_files, error, status = validate_upload_batch(files, UPLOAD_FOLDER_2)

    if error:
        return jsonify({"error": error}), status

    if not os.path.exists(KNOWN_ENCODINGS_PATH) or not os.path.exists(KNOWN_LABELS_PATH):
        return jsonify({
            "error": "No known faces uploaded. Please upload reference images first."
        }), 400

    known_encodings = np.load(KNOWN_ENCODINGS_PATH, allow_pickle=True)
    known_labels = np.load(KNOWN_LABELS_PATH, allow_pickle=True)
    print(known_labels)

    for f, filename in validated_files:
        file_path = save_upload(f, UPLOAD_FOLDER_2, filename)

        if file_path is None:
            return jsonify({"error": f"File '{filename}' already exists."
         }), 409

        if os.path.isfile(file_path):
            try:
                image = face_recognition.load_image_file(file_path)
                face_locations = face_recognition.face_locations(image)

                 # matched_labels = set()
                l=[]
                c = 0  #counter for matched faces

                if len(face_locations) > 0:
                    face_enc = face_recognition.face_encodings(image, face_locations)

                    for face_encoding, (top, right, bottom, left) in zip(face_enc, face_locations):
                    # Compare against known encodings
                        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
                        distances = face_recognition.face_distance(known_encodings, face_encoding)

                        if True in matches:
                            best_match_index = np.argmin(distances)
                            # Check distance threshold for the best match
                            if distances[best_match_index] < 0.5:
                                #matched_labels.add(known_labels[best_match_index])
                                c += 1
                                l.append(c)
                                print(f"Match found for {filename}: " f"Label {known_labels[best_match_index]}")

                # Save the image only if both known faces are detected
                #required_labels = {1, 2}
                if set(l) == set(known_labels):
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

