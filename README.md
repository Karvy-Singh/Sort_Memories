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

## Route tests

In a Python 3.12 virtual environment, install the test dependencies once with
`python -m pip install -r requirements-test.txt`. Run from the repository root:

```bash
python -m pytest -q -rx tests
```

From another directory, pass the absolute path to `tests` instead. The suite
uses Flask's test client, real NumPy files and a fresh temporary working
folder per case. Face detection and comparison are mocked; no user photos,
model files, dlib or running server are required.

`-rx` shows known gaps: the missing homepage, upload validation (#2), and
repeat uploads and empty detections (#3). Remove the corresponding `xfail`
as each behavior is fixed. The tests do not change application behavior.
