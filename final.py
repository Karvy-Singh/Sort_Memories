from PIL import Image, UnidentifiedImageError
from flask import (Flask, jsonify, request, render_template, redirect, url_for, send_from_directory, abort)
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

