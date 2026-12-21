# Sort_Memories

## Brief

Sort photos based on the criteria of "Me with my favorite people (x, y, z...)" out of a bunch of group photos/random photos.

## Overview

In scenarios where you have a collection of photos from a public event and want to find yourself or specific individuals:

1. **Upload Sample Pictures** of each individual for face detection on `local_host/upload`.
2. **Upload Group Pictures** for recognition and sorting on `local_host/recog`.

The sorted images will be available in the "saved_data" directory in your current directory.

## Instructions

### 1. Upload Sample Pictures

- Navigate to `local_host/upload`.
- Upload sample images of individuals for face detection.

### 2. Upload Group Pictures

- Navigate to `local_host/recog`.
- Select the people to look for. Choose **All** to require everyone selected or **Any** to require at least one. By default, all enrolled people are required.
- Upload group photos. Each result shows why it was kept or skipped. Repeat detections and multiple references count once per person.

Set these environment variables before starting the app to adjust matching.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MATCH_DISTANCE` | `0.5` | Maximum face distance (exclusive). Lower values are stricter. |
| `FACE_MIN_MARGIN` | `0` | Minimum distance gap between the two closest people. A larger gap requirement rejects more uncertain matches. Exact ties are always rejected. |

### 3. View Results

- After processing, the sorted images will be available in the `saved_data` directory within your current directory.

## SETUP

### 1. Clone and Navigate to Repository
```bash
git clone https://github.com/Karvy-Singh/Sort_Memories.git
cd Sort_Memories
```
### 2. Set Up Virtual Environment
```bash
python -m venv env
source env/bin/activate  # On Windows use `env\Scripts\activate`
```
### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

If the environment was created before the current requirements were added, install
the missing packaging dependency explicitly:
```bash
pip install "setuptools<81"
```
### 4. Run the Application
```bash
source env/bin/activate  # On Windows use `env\Scripts\activate`
python final.py
```
visit ```http://localhost:5000``` or any other port as displayed on terminal to run the application and follow the above mentioned steps.

To run with Flask debug mode enabled locally:
```bash
APP_ENV=development python final.py
```

## Configuration

Runtime settings are loaded in `config.py` from environment variables with safe defaults that preserve local behavior while keeping `DEBUG` disabled by default outside local development. See `.env.example` for a ready-to-copy template.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` (or `FLASK_ENV`) | `production` | Environment profile (`production`, `development`, or `testing`). |
| `FLASK_DEBUG` (or `DEBUG`) | `false` (`true` in `development`) | Enables Flask debug mode locally; always disabled when `APP_ENV=production`. |
| `SECRET_KEY` | Random 32 bytes | Flask session signing key for flash messages across requests/workers. |
| `HOST` (or `FLASK_RUN_HOST`) | `127.0.0.1` | Host interface to bind when running `python final.py`. |
| `PORT` (or `FLASK_RUN_PORT`) | `5000` | Port to listen on when running `python final.py`. |
| `BASE_DIR` (or `SORT_MEMORIES_BASE_DIR`) | Current working directory | Base path used to resolve relative paths and default storage locations. |
| `UPLOAD_FOLDER` | `<BASE_DIR>/uploads` | Reference upload directory path. |
| `UPLOAD_FOLDER_2` | `<BASE_DIR>/uploads2` | Staging directory for group photo uploads during recognition. |
| `SAVED_DATA_FOLDER` | `<BASE_DIR>/saved_data` | Directory where matched group photos are saved and served from. |
| `UPLOAD_TEMP_DIR` (or `TEMP_DIR`) | System temp directory | Parent directory for per-request temporary upload staging folders. |
| `ENROLLMENT_ARCHIVE_PATH` | `<BASE_DIR>/enrollment.npz` | Path to the named-people enrollment archive. |
| `KNOWN_ENCODINGS_PATH` | `<BASE_DIR>/known_encodings.npy` | Legacy reference face encodings path (used for import if no archive exists). |
| `KNOWN_LABELS_PATH` | `<BASE_DIR>/known_labels.npy` | Path to stored reference face labels. |
| `MATCH_DISTANCE` (or `FACE_MATCH_TOLERANCE`) | `0.5` | Face distance threshold for matches (must be `> 0`; lower is stricter). |
| `MAX_DASHBOARD_PHOTOS` | `12` | Maximum number of kept photos shown on the home dashboard. |
| `ALLOWED_EXTENSIONS` | `jpg,jpeg,png` | Comma-separated allowed image extensions (subset of `jpg,jpeg,png`). |
| `MAX_FILES_PER_REQUEST` | `100` | Maximum number of files accepted in a single upload request. |
| `MAX_UPLOAD_SIZE` | `10485760` (10 MiB) | Maximum allowed size in bytes for each uploaded image. |
| `MAX_CONTENT_LENGTH` | `209715200` (200 MiB) | Maximum total HTTP request payload size in bytes. |

### Production-like startup

Use a WSGI server such as Gunicorn with `APP_ENV=production` so debug mode stays disabled:
```bash
APP_ENV=production gunicorn -b 0.0.0.0:5000 final:facerecog
```




## Running tests

```sh
pip install -r requirements-test.txt
python -m pytest
```

Face recognition is replaced by a fake, so the tests need no dlib build, models or real photos. All files are written to temporary directories.
