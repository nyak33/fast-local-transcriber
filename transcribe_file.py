from __future__ import annotations

import importlib.util
import os
import queue
import sys
import threading
from pathlib import Path
from tkinter import BooleanVar, StringVar, Text, Tk, TclError, filedialog, messagebox, ttk


DEFAULT_MODEL_NAME = "tiny"
DEFAULT_SAVE_SRT = True
DEFAULT_OVERWRITE = False
SUPPORTED_EXTENSIONS = {".mp4", ".mp3", ".wav", ".m4a"}
MODEL_OPTIONS = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "distil-small.en",
    "distil-large-v3",
)
CUDA_RUNTIME_DIRS = (
    Path(__file__).resolve().parent / "cuda_runtime" / "bin",
    Path(__file__).resolve().parent / "cuda_runtime",
)


def is_faster_whisper_installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def prepare_cuda_runtime() -> None:
    for directory in CUDA_RUNTIME_DIRS:
        if directory.exists():
            _prepend_to_path(directory)


def _prepend_to_path(directory: Path) -> None:
    directory_text = str(directory)
    current_path = os.environ.get("PATH", "")
    if directory_text.lower() in current_path.lower():
        return
    os.environ["PATH"] = directory_text + os.pathsep + current_path


def get_faster_whisper_module():
    try:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "faster-whisper is not installed for this Python interpreter.\n\n"
            f'Run:\n"{sys.executable}" -m pip install -r requirements.txt'
        ) from exc

    return WhisperModel, BatchedInferencePipeline


def detect_backend() -> tuple[str, str]:
    prepare_cuda_runtime()
    try:
        import ctranslate2
    except ModuleNotFoundError:
        return "cpu", "int8"

    if ctranslate2.get_cuda_device_count() > 0:
        return "cuda", "int8_float16"

    return "cpu", "int8"


def format_srt_timestamp(seconds: float) -> str:
    total_milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def write_utf8(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def validate_media_path(media_path: Path) -> None:
    if not media_path.exists() or not media_path.is_file():
        raise FileNotFoundError(f"Selected file does not exist: {media_path}")

    if media_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type: {media_path.suffix}. Supported types: {supported}")


def build_srt(segments: list[object]) -> str:
    blocks: list[str] = []
    for index, segment in enumerate(segments, start=1):
        start = format_srt_timestamp(float(segment.start))
        end = format_srt_timestamp(float(segment.end))
        text = str(segment.text).strip()
        blocks.append(f"{index}\n{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def transcribe_with_backend(media_path: Path, model_name: str, device: str, compute_type: str):
    prepare_cuda_runtime()
    WhisperModel, BatchedInferencePipeline = get_faster_whisper_module()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    batched_model = BatchedInferencePipeline(model=model)
    segments, info = batched_model.transcribe(str(media_path), batch_size=8)
    return list(segments), info


def transcribe_media(
    media_path: Path,
    model_name: str,
    save_srt: bool,
    overwrite: bool,
    logger,
) -> dict[str, int]:
    total_found = 1
    transcribed = 0
    skipped = 0
    failed = 0

    validate_media_path(media_path)

    txt_path = media_path.with_suffix(".txt")
    srt_path = media_path.with_suffix(".srt")

    logger(f"Processing: {media_path.name}")

    if txt_path.exists() and not overwrite:
        logger(f"Skipping: transcript already exists at {txt_path.name}")
        skipped = 1
        return {
            "total_found": total_found,
            "transcribed": transcribed,
            "skipped": skipped,
            "failed": failed,
        }

    primary_device, primary_compute_type = detect_backend()
    logger(f"Loading model: {model_name}")
    logger(f"Using backend: {primary_device} ({primary_compute_type})")
    logger("Transcribing...")

    try:
        segments, info = transcribe_with_backend(media_path, model_name, primary_device, primary_compute_type)
    except Exception as exc:
        if primary_device != "cuda":
            raise
        error_text = str(exc)
        if "cublas64_12.dll" in error_text.lower():
            logger("GPU backend failed: missing CUDA runtime libraries (cuBLAS/cuDNN for CUDA 12).")
        else:
            logger(f"GPU backend failed: {error_text}")
        logger("Falling back to CPU (int8) mode.")
        segments, info = transcribe_with_backend(media_path, model_name, "cpu", "int8")

    transcript_text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
    write_utf8(txt_path, transcript_text + ("\n" if transcript_text else ""))
    logger(f"Saved transcript: {txt_path.name}")

    if getattr(info, "language", None):
        logger(f"Detected language: {info.language}")

    if save_srt:
        write_utf8(srt_path, build_srt(segments))
        logger(f"Saved subtitles: {srt_path.name}")

    transcribed = 1
    return {
        "total_found": total_found,
        "transcribed": transcribed,
        "skipped": skipped,
        "failed": failed,
    }


class TranscribeApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Fast Local Transcription")
        self.root.geometry("760x520")
        self.root.minsize(680, 480)

        self.file_path_var = StringVar()
        self.model_name_var = StringVar(value=DEFAULT_MODEL_NAME)
        self.save_srt_var = BooleanVar(value=DEFAULT_SAVE_SRT)
        self.overwrite_var = BooleanVar(value=DEFAULT_OVERWRITE)
        self.summary_var = StringVar(value="Summary: total files found: 0 | transcribed: 0 | skipped: 0 | failed: 0")

        self.message_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.is_running = False

        self._build_ui()
        self.root.after(100, self._process_messages)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(5, weight=1)

        title = ttk.Label(main, text="Fast Local Transcription", font=("Segoe UI", 16, "bold"))
        title.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))

        ttk.Label(main, text="Media file").grid(row=1, column=0, sticky="w", padx=(0, 8))
        self.file_entry = ttk.Entry(main, textvariable=self.file_path_var)
        self.file_entry.grid(row=1, column=1, sticky="ew")
        self.browse_button = ttk.Button(main, text="Browse...", command=self.browse_file)
        self.browse_button.grid(row=1, column=2, sticky="e", padx=(8, 0))

        ttk.Label(main, text="Model").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=(12, 0))
        self.model_box = ttk.Combobox(
            main,
            textvariable=self.model_name_var,
            values=MODEL_OPTIONS,
            state="readonly",
        )
        self.model_box.grid(row=2, column=1, sticky="w", pady=(12, 0))

        options = ttk.Frame(main)
        options.grid(row=3, column=0, columnspan=3, sticky="w", pady=(12, 12))
        self.srt_check = ttk.Checkbutton(options, text="Save .srt subtitle file", variable=self.save_srt_var)
        self.srt_check.pack(side="left")
        self.overwrite_check = ttk.Checkbutton(options, text="Overwrite existing .txt", variable=self.overwrite_var)
        self.overwrite_check.pack(side="left", padx=(16, 0))

        ttk.Label(main, text="Progress").grid(row=4, column=0, columnspan=3, sticky="w")
        self.log_output = Text(main, wrap="word", height=16, state="disabled")
        self.log_output.grid(row=5, column=0, columnspan=3, sticky="nsew", pady=(6, 12))

        self.status_label = ttk.Label(main, textvariable=self.summary_var)
        self.status_label.grid(row=6, column=0, columnspan=2, sticky="w")

        self.transcribe_button = ttk.Button(main, text="Transcribe", command=self.start_transcription)
        self.transcribe_button.grid(row=6, column=2, sticky="e")

        device, compute_type = detect_backend()
        self._append_log("Environment check\n")
        self._append_log(f"- faster-whisper installed: {'yes' if is_faster_whisper_installed() else 'no'}\n")
        self._append_log(f"- backend: {device} ({compute_type})\n\n")

    def browse_file(self) -> None:
        try:
            selected = filedialog.askopenfilename(
                title="Choose an audio or video file to transcribe",
                filetypes=[
                    ("Supported media", "*.mp4 *.mp3 *.wav *.m4a"),
                    ("MP4 files", "*.mp4"),
                    ("MP3 files", "*.mp3"),
                    ("WAV files", "*.wav"),
                    ("M4A files", "*.m4a"),
                    ("All files", "*.*"),
                ],
            )
        except TclError as exc:
            messagebox.showerror("File Picker Error", f"Could not open the file picker.\n\n{exc}")
            return

        if selected:
            self.file_path_var.set(selected)

    def start_transcription(self) -> None:
        if self.is_running:
            return

        media_path_text = self.file_path_var.get().strip()
        if not media_path_text:
            messagebox.showwarning("No File Selected", "Choose a supported media file before starting.")
            return

        model_name = self.model_name_var.get().strip()
        if not model_name:
            messagebox.showwarning("Missing Model", "Choose a model before starting.")
            return

        self._set_running(True)
        self._clear_log()
        self._append_log("Starting transcription...\n")

        worker = threading.Thread(
            target=self._run_transcription,
            args=(Path(media_path_text), model_name, self.save_srt_var.get(), self.overwrite_var.get()),
            daemon=True,
        )
        worker.start()

    def _run_transcription(self, media_path: Path, model_name: str, save_srt: bool, overwrite: bool) -> None:
        def logger(message: str) -> None:
            self.message_queue.put(("log", message))

        try:
            summary = transcribe_media(media_path, model_name, save_srt, overwrite, logger)
            self.message_queue.put(("summary", summary))
            self.message_queue.put(("done", None))
        except Exception as exc:
            summary = {"total_found": 0, "transcribed": 0, "skipped": 0, "failed": 1}
            if media_path.exists() and media_path.is_file() and media_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                summary["total_found"] = 1
            self.message_queue.put(("error", str(exc)))
            self.message_queue.put(("summary", summary))
            self.message_queue.put(("done", None))

    def _process_messages(self) -> None:
        while True:
            try:
                message_type, payload = self.message_queue.get_nowait()
            except queue.Empty:
                break

            if message_type == "log":
                self._append_log(f"{payload}\n")
            elif message_type == "summary":
                summary = payload
                self.summary_var.set(
                    "Summary: "
                    f"total files found: {summary['total_found']} | "
                    f"transcribed: {summary['transcribed']} | "
                    f"skipped: {summary['skipped']} | "
                    f"failed: {summary['failed']}"
                )
            elif message_type == "error":
                self._append_log(f"Error: {payload}\n")
                messagebox.showerror("Transcription Error", str(payload))
            elif message_type == "done":
                self._set_running(False)

        self.root.after(100, self._process_messages)

    def _append_log(self, message: str) -> None:
        self.log_output.configure(state="normal")
        self.log_output.insert("end", message)
        self.log_output.see("end")
        self.log_output.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_output.configure(state="normal")
        self.log_output.delete("1.0", "end")
        self.log_output.configure(state="disabled")

    def _set_running(self, running: bool) -> None:
        self.is_running = running
        state = "disabled" if running else "normal"
        combo_state = "disabled" if running else "readonly"
        self.file_entry.configure(state=state)
        self.browse_button.configure(state=state)
        self.model_box.configure(state=combo_state)
        self.srt_check.configure(state=state)
        self.overwrite_check.configure(state=state)
        self.transcribe_button.configure(state=state)


def main() -> None:
    prepare_cuda_runtime()
    root = Tk()
    try:
        root.iconname("Fast Local Transcription")
    except TclError:
        pass
    app = TranscribeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
