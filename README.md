# Sort_Memories

Find matching photos in a local batch using reference portraits.

## Setup

The requirements file specifies Python 3.12.7 or newer. Start with Python 3.12. The project does not publish a tested OS or Python matrix. The commands below use macOS or Linux. The upstream face-recognition package does not officially support native Windows.

```sh
git clone https://github.com/Karvy-Singh/Sort_Memories.git
cd Sort_Memories
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt Flask-Cors
python final.py
```

Flask-Cors is listed separately because the application imports it and the current requirements file omits it.

## Usage

1. Open http://127.0.0.1:5000/upload. Use the port displayed in the terminal if it differs. The current app has no separate homepage.
2. Upload clear reference portraits. If a reference image has multiple faces, the app selects the largest face.
3. On the redirected `/recog` page, upload the group photos. Start with small batches of JPEG or PNG files. The app relies on its image decoder and does not define its own upload size limit.
4. Open `saved_data/` from the directory where you started the app. Matches are copied there. The current app has no separate results gallery.

## Troubleshooting

- **dlib fails to build:** Install CMake and a C++ compiler, ensure both are on your PATH, and retry inside the virtual environment. On macOS, Xcode Command Line Tools provide the compiler.
- **Python cannot import a dependency:** Activate the environment and run the install and startup commands with the same Python interpreter.
- **The root URL shows 404:** Open `/upload` directly.
- **No matches appear:** Check the terminal for decoding errors or missing reference faces. Retry with a clear reference portrait and a small JPEG or PNG batch. Existing files in `saved_data/` can be from an earlier run.
- **A second reference upload fails:** Restart the server to recreate the reference upload folder.

## Local files and privacy

The development server processes photos on your machine. It saves temporary reference uploads in `uploads/`, group uploads in `uploads2/`, and matches in `saved_data/`. It saves reference face data as `known_encodings.npy` and `known_labels.npy`. The reference upload folder is removed after processing, but the other files may remain after the browser closes. Keep personal photos and face data out of commits and pull requests.

## Contributing

Fork the repository, clone your fork, and create a branch for your change. Follow the setup above. There is no automated test suite in the current checkout. For a manual check, try both upload forms with images you have permission to use and inspect `saved_data/` for the expected output. Open a pull request against upstream `main`, link the issue, and describe the platform and checks you used.
