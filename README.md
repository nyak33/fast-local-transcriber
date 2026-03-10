# Fast Local Transcription Tool for Windows

This project provides a simple Tkinter desktop app that lets you choose one supported media file and transcribes it locally with `faster-whisper`.

Supported input formats:

- `.mp4`
- `.mp3`
- `.wav`
- `.m4a`

Outputs written beside the selected media file:

- `<original_name>.txt`
- `<original_name>.srt` when subtitle output is enabled

## Files

- `transcribe_file.py`
- `requirements.txt`

## Install

1. Open PowerShell in this folder.
2. Create a virtual environment:

```powershell
python -m venv .venv
```

3. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
pip install -r requirements.txt
```

If you run the app with a specific Python path, install packages with that same interpreter:

```powershell
C:\Users\faati\AppData\Local\Programs\Python\Python313\python.exe -m pip install -r requirements.txt
```

## Runtime Notes

The app now uses `faster-whisper`, which relies on `PyAV` for media decoding. In normal use, you do not need to install system FFmpeg just to run the app.

If your machine has a supported NVIDIA GPU and the required CUDA runtime libraries are available, the app will use GPU automatically. Otherwise it falls back to CPU.

This project can also use a local `cuda_runtime` folder beside `transcribe_file.py`. If those DLLs are present there, the app adds them to `PATH` automatically at startup.

The `cuda_runtime` folder is intended for local use and is not committed to GitHub because the vendor DLLs are very large.

## Usage

Run the app:

```powershell
python transcribe_file.py
```

The app window lets you:

- browse for one supported media file
- choose a transcription model
- enable or disable `.srt` output
- enable or disable overwrite of existing `.txt` output
- start transcription and watch progress in the window
- see a final summary inside the app

## Defaults

The app starts with these defaults in `transcribe_file.py`:

```python
DEFAULT_MODEL_NAME = "tiny"
DEFAULT_SAVE_SRT = True
DEFAULT_OVERWRITE = False
```

- `DEFAULT_MODEL_NAME`: default model selected in the GUI
- `DEFAULT_SAVE_SRT`: initial checkbox state for subtitle output
- `DEFAULT_OVERWRITE`: initial checkbox state for replacing an existing transcript

Recommended defaults:

- `tiny`: fastest
- `base`: still fast, better accuracy
- `small` and above: slower, higher accuracy

## Behavior

- The app validates the selected file before transcription starts.
- If `<original_name>.txt` already exists and overwrite is off, the file is skipped.
- The app writes transcript output in UTF-8.
- The app prefers GPU automatically when available and falls back to CPU if GPU startup fails.
- The progress panel shows:
  - file processing
  - model loading
  - selected backend
  - transcription state
  - saved output files
- The summary line shows:
  - `total files found`
  - `transcribed`
  - `skipped`
  - `failed`

## Troubleshooting

### `No module named faster_whisper`

Your environment does not have the dependency installed for the Python interpreter you used to launch the app. Activate the virtual environment and run:

```powershell
pip install -r requirements.txt
```

If you launch the script with a full Python path, install with that same interpreter:

```powershell
C:\Users\faati\AppData\Local\Programs\Python\Python313\python.exe -m pip install -r requirements.txt
```

### GPU is not being used

The app can only use GPU if `ctranslate2` can see both your NVIDIA GPU and the required CUDA runtime libraries. On Windows, a visible GPU alone is not enough.

If GPU startup fails, the app falls back to CPU automatically.

If you see a message about `cublas64_12.dll`, your system is missing the CUDA 12 runtime DLLs needed by `faster-whisper` on Windows.

### Backend install fails

This is usually a local Python environment or wheel compatibility issue. Try:

- upgrading `pip`
- using a fresh virtual environment
- using a Python version that has compatible local wheels for your platform

Example:

```powershell
python -m pip install --upgrade pip
```

### The app window or file picker does not open

Your Python installation may be missing Tkinter support. Install a standard Windows Python distribution that includes Tkinter.

### The app says the file type is unsupported

Only these file extensions are accepted:

- `.mp4`
- `.mp3`
- `.wav`
- `.m4a`

### The app skips the file

That means a transcript file with the same base name already exists and the overwrite checkbox is off.

Turn on `Overwrite existing .txt` in the window to force regeneration.
