import io
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import gradio as gr
import numpy as np
from scipy.io import wavfile


TIMECODE_PATTERN = re.compile(
    r"^(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})(?!\d)"
)
# Styling that subtitle files carry and that must not be read aloud: <i>, <font ...>, {\an8}
MARKUP_PATTERN = re.compile(r"</?(?:i|b|u|s|font)(?:\s[^<>]*)?>|\{\\[^{}]*\}", re.IGNORECASE)

# One engine may have to download and load its model on the first line.
REQUEST_TIMEOUT_SECONDS = 30 * 60
# Errors that every following line would hit too: wrong address or key, unknown model, engine not there.
FATAL_HTTP_STATUSES = {401, 403, 404, 503}
DEFAULT_OUTPUT_DIR = os.path.join("outputs", "srt_speech")


def parse_srt_content(content: str) -> List[Dict]:
    """Parse raw SRT file content into a list of segment dicts.

    Each segment dict contains: index (int), start (str), end (str), text (str).

    The parser is intentionally tolerant: it skips malformed blocks instead of raising.
    """
    segments: List[Dict] = []
    # Normalize newlines
    content = content.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    # Split on blank lines (two or more newlines)
    raw_blocks = re.split(r"\n\s*\n", content.strip())

    for block in raw_blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        # The timecode is the first line, or the second one after the index
        for offset, line in enumerate(lines[:2]):
            m = TIMECODE_PATTERN.match(line)
            if m:
                break
        else:
            continue
        text = MARKUP_PATTERN.sub("", " ".join(lines[offset + 1 :]))
        text = " ".join(text.split())
        if not text:
            continue
        segments.append(
            {
                "index": len(segments) + 1,
                "start": m.group("start"),
                "end": m.group("end"),
                "text": text,
            }
        )
    return segments


def read_srt_file(path: str) -> str:
    """Read an SRT file as UTF-8, or UTF-16 when it has a byte order mark."""
    with open(path, "rb") as f:
        data = f.read()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        raise ValueError("the file is not UTF-8 text; save it as UTF-8 and try again")


def timecode_to_seconds(timecode: str) -> float:
    hours, minutes, seconds = timecode.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def uploaded_paths(files) -> List[str]:
    """Paths of the uploaded files. Gradio and its stand-ins pass paths or file objects."""
    paths = []
    for f in files or []:
        path = f if isinstance(f, str) else getattr(f, "name", None)
        if path and os.path.isfile(path):
            paths.append(str(path))
    return paths


def write_segments_to_json(segments: List[Dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)


def process_srt_files(file_paths: List[str], output_dir: str) -> Dict:
    """Process multiple SRT files sequentially and write JSON per file.

    Args:
        file_paths: list of raw .srt file paths.
        output_dir: destination directory for JSON outputs (created if absent).

    Returns summary dict including per-file stats.
    """
    os.makedirs(output_dir, exist_ok=True)
    summary = {"output_dir": output_dir, "files": []}
    for path in file_paths:
        if not path.lower().endswith(".srt"):
            continue
        try:
            segments = parse_srt_content(read_srt_file(path))
            base = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join(output_dir, f"{base}.json")
            write_segments_to_json(segments, out_path)
            summary["files"].append(
                {
                    "file": os.path.basename(path),
                    "segments": len(segments),
                    "output_json": out_path,
                }
            )
        except Exception as e:
            summary["files"].append(
                {
                    "file": os.path.basename(path),
                    "error": str(e),
                    "segments": 0,
                }
            )
    return summary


def resolve_output_dir(output_dir_text: str) -> str:
    return os.path.abspath((output_dir_text or "").strip() or DEFAULT_OUTPUT_DIR)


def multi_srt_import(files: List[Tuple[str]], output_dir_text: str):
    """Gradio interface function to import & parse multiple SRT files.

    Parameters:
        files: Provided by gr.Files; paths or objects with a .name attribute.
        output_dir_text: Optional directory path string; if blank, outputs/srt_speech.

    Returns: JSON-serializable summary dict.
    """
    output_dir = resolve_output_dir(output_dir_text)
    summary = process_srt_files(uploaded_paths(files), output_dir)
    # Simple aggregate stats
    total_segments = sum(x.get("segments", 0) for x in summary["files"])
    summary["total_segments"] = total_segments
    summary["file_count"] = len(summary["files"])
    return summary


# ---------------------------------------------------------------- speech API


class SpeechError(Exception):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


def _app_setting(key: str):
    """A setting of the OpenAI TTS API, when running inside TTS WebUI."""
    try:
        from tts_webui.config.config_utils import get_config_value

        return get_config_value("extension_openai_tts_api", key, None)
    except Exception:
        return None


def default_api_url() -> str:
    """OPENAI_PROXY_HOST is the address of the API of the app that started this process."""
    url = os.environ.get("OPENAI_PROXY_HOST") or f"http://127.0.0.1:{_app_setting('port') or 7778}"
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A redirect would carry the API key to another address.
    def redirect_request(self, *args, **kwargs):
        return None


def _api_base(url: str) -> str:
    url = (url or "").strip().rstrip("/") or default_api_url()
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise SpeechError("the API address must start with http:// or https://", fatal=True)
    return url


def _api_key(url: str, typed: str) -> Optional[str]:
    if (typed or "").strip():
        return typed.strip()
    # The app's own key goes to the app's own API only, never to another address.
    if _api_base(url) != _api_base(default_api_url()):
        return None
    return os.environ.get("OPENAI_API_KEY") or _app_setting("api_key") or None


def _error_text(body: bytes) -> str:
    text = body.decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
        error = data.get("error", data.get("detail", data))
        if isinstance(error, dict):
            error = error.get("message", error)
        return str(error)[:500]
    except (ValueError, AttributeError):
        return text[:500]


def api_request(url: str, path: str, api_key: str = "", payload: Optional[Dict] = None) -> bytes:
    base = _api_base(url)
    headers = {"Content-Type": "application/json"}
    key = _api_key(url, api_key)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    # A system proxy must not be asked for an address on this machine.
    local = urllib.parse.urlsplit(base).hostname in ("127.0.0.1", "localhost", "::1")
    handlers = [_NoRedirect()] + ([urllib.request.ProxyHandler({})] if local else [])
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        raise SpeechError(
            f"the API answered {e.code}: {_error_text(e.read())}",
            fatal=e.code in FATAL_HTTP_STATUSES,
        )
    except urllib.error.URLError as e:
        raise SpeechError(
            f"cannot reach the API at {base} ({e.reason}). Is the OpenAI TTS API started?",
            fatal=True,
        )
    except OSError as e:
        raise SpeechError(f"the request to the API failed: {e}")


def wav_to_int16(data: bytes) -> Tuple[int, np.ndarray]:
    if data[:4] != b"RIFF":
        raise SpeechError("the API did not answer with WAV audio")
    rate, audio = wavfile.read(io.BytesIO(data))
    if audio.dtype.kind == "f":
        audio = (np.clip(np.nan_to_num(audio), -1.0, 1.0) * 32767).astype(np.int16)
    elif audio.dtype == np.int32:
        audio = (audio >> 16).astype(np.int16)
    elif audio.dtype == np.uint8:
        audio = ((audio.astype(np.int16) - 128) * 256).astype(np.int16)
    return rate, audio


def parse_params(params_text: str) -> Dict:
    if not (params_text or "").strip():
        return {}
    try:
        params = json.loads(params_text)
    except ValueError as e:
        raise SpeechError(f"engine parameters are not valid JSON: {e}", fatal=True)
    if not isinstance(params, dict):
        raise SpeechError('engine parameters must be a JSON object, such as {"language_id": "de"}', fatal=True)
    return params


def make_synthesizer(url, api_key, model, voice, speed, params_text) -> Callable:
    """A function text -> (sample_rate, int16 samples) that calls /v1/audio/speech."""
    model = (model or "").strip()
    if not model:
        raise SpeechError("enter a model name", fatal=True)
    request = {"model": model, "response_format": "wav", "speed": float(speed)}
    if (voice or "").strip():
        request["voice"] = voice.strip()
    params = parse_params(params_text)
    if params:
        request["params"] = params

    def synthesize(text: str):
        return wav_to_int16(api_request(url, "/v1/audio/speech", api_key, {**request, "input": text}))

    return synthesize


def save_wav(output_dir: str, name: str, rate: int, parts: List[np.ndarray]) -> str:
    """Write name.wav, or "name (2).wav" and so on: an existing file is never replaced."""
    number = 1
    while True:
        suffix = "" if number == 1 else f" ({number})"
        path = os.path.join(output_dir, f"{name}{suffix}.wav")
        try:
            with open(path, "xb") as f:
                wavfile.write(f, rate, np.concatenate(parts))
            return path
        except FileExistsError:
            number += 1


def speak_srt_files(
    file_paths: List[str],
    output_dir: str,
    synthesize: Callable,
    keep_timing: bool = True,
    gap_seconds: float = 0.3,
    should_stop: Callable[[], bool] = lambda: False,
) -> Iterator[str]:
    """Make one WAV per SRT file, one subtitle at a time, yielding progress lines.

    keep_timing puts each subtitle at its start time (or right after the one before,
    when that is still being spoken); otherwise gap_seconds of silence separate them.
    A file that fails or is stopped midway keeps its audio as "<name>.partial.wav".
    """
    os.makedirs(output_dir, exist_ok=True)
    saved = 0
    for number, path in enumerate(file_paths, start=1):
        name = os.path.splitext(os.path.basename(path))[0]
        label = f"[{number}/{len(file_paths)}] {os.path.basename(path)}"
        try:
            segments = parse_srt_content(read_srt_file(path))
        except (OSError, ValueError) as e:
            yield f"{label}: skipped, {e}"
            continue
        if not segments:
            yield f"{label}: skipped, no subtitles found"
            continue

        parts: List[np.ndarray] = []
        rate, length, late = 0, 0, 0
        problem, abort = "", False
        for segment in segments:
            if should_stop():
                problem, abort = "stopped", True
                break
            yield f"{label}: subtitle {segment['index']} of {len(segments)}"
            try:
                segment_rate, audio = synthesize(segment["text"])
                if rate and (segment_rate != rate or audio.shape[1:] != parts[0].shape[1:]):
                    raise SpeechError("the audio format changed between subtitles")
            except SpeechError as e:
                problem, abort = f"subtitle {segment['index']}: {e}", e.fatal
                break
            except Exception as e:  # one bad answer must not end the whole batch
                problem = f"subtitle {segment['index']}: {e}"
                break
            rate = segment_rate
            if keep_timing:
                silence = int(round(timecode_to_seconds(segment["start"]) * rate)) - length
                if silence < 0 and parts:
                    late += 1
            else:
                silence = int(round(float(gap_seconds) * rate)) if parts else 0
            if silence > 0:
                parts.append(np.zeros((silence,) + audio.shape[1:], dtype=np.int16))
                length += silence
            parts.append(audio)
            length += len(audio)

        try:
            out_path = save_wav(output_dir, name + (".partial" if problem else ""), rate, parts) if parts else ""
        except (OSError, ValueError) as e:
            yield f"{label}: could not save the audio, {e}"
            continue
        if problem:
            kept = f" (audio so far: {out_path})" if out_path else ""
            yield f"{label}: {problem}{kept}"
        else:
            saved += 1
            note = f", {late} subtitle(s) started late because the speech before ran long" if late else ""
            yield f"{label}: saved {out_path}{note}"
        if abort:
            break
    yield f"Done: {saved} of {len(file_paths)} file(s) saved in {output_dir}"


# ------------------------------------------------------------------------- UI

_stop_requested = threading.Event()
PROGRESS_PATTERN = re.compile(r": subtitle \d+ of \d+$")


def request_stop():
    _stop_requested.set()


def generate_speech(
    files, output_dir_text, url, api_key, model, voice, speed, params_text, keep_timing, gap_seconds
):
    """Gradio handler: yields the log so far after every step."""
    _stop_requested.clear()
    paths = [p for p in uploaded_paths(files) if p.lower().endswith(".srt")]
    if not paths:
        yield "Select one or more .srt files first."
        return
    log: List[str] = []
    try:
        synthesize = make_synthesizer(url, api_key, model, voice, speed, params_text)
        for line in speak_srt_files(
            paths,
            resolve_output_dir(output_dir_text),
            synthesize,
            keep_timing,
            gap_seconds,
            _stop_requested.is_set,
        ):
            # "subtitle 3 of 90" lines are replaced by what comes next, so the log stays short
            if log and PROGRESS_PATTERN.search(log[-1]):
                log.pop()
            log.append(line)
            yield "\n".join(log)
    except (SpeechError, OSError) as e:
        yield "\n".join(log + [f"Error: {e}"])


def list_voices(url, api_key, model):
    """The models the API offers and the voices of the chosen one."""
    result = {}
    try:
        models = json.loads(api_request(url, "/v1/models", api_key))
        result["models"] = [m.get("id") for m in models.get("data", [])]
    except (SpeechError, ValueError, AttributeError) as e:
        result["models_error"] = str(e)
    try:
        name = urllib.parse.quote((model or "").strip(), safe="")
        voices = json.loads(api_request(url, f"/v1/audio/voices/{name}", api_key))
        result["voices"] = voices.get("voices", voices)
    except (SpeechError, ValueError, AttributeError) as e:
        result["voices_error"] = str(e)
    return result


def srt_tools_ui():
    gr.Markdown(
        """
    # SRT to Speech

    Turn several `.srt` subtitle files into speech: the files are processed one after another, one subtitle
    at a time, and each SRT becomes one `.wav` file in the output folder.

    1. Start the **OpenAI TTS API** and have a text-to-speech model installed.
    2. Select one or more `.srt` files and enter the model (and a voice, if you want a particular one).
    3. Click **Generate speech**. The first subtitle can take a while: the model has to load.
    """
    )

    with gr.Row():
        srt_files = gr.Files(label="SRT files", file_types=[".srt"], file_count="multiple")
        output_dir = gr.Textbox(label="Output folder (optional)", placeholder=DEFAULT_OUTPUT_DIR)

    with gr.Row():
        model = gr.Textbox(label="Model", value="kokoro", info="For example kokoro, chatterbox, mms")
        voice = gr.Textbox(label="Voice (optional)", info="Use 'List models and voices' to see the values")
        speed = gr.Slider(label="Speed", minimum=0.5, maximum=2.0, step=0.05, value=1.0)

    with gr.Row():
        keep_timing = gr.Checkbox(label="Follow subtitle timing", value=True)
        gap_seconds = gr.Slider(
            label="Pause between subtitles in seconds (when timing is not followed)",
            minimum=0.0,
            maximum=3.0,
            step=0.1,
            value=0.3,
        )

    with gr.Accordion("Engine parameters and API connection", open=False):
        params_text = gr.Textbox(
            label="Engine parameters (JSON, optional)",
            placeholder='{"model_name": "multilingual", "language_id": "de"}',
        )
        with gr.Row():
            url = gr.Textbox(label="API address", value=default_api_url())
            api_key = gr.Textbox(
                label="API key", type="password", placeholder="Blank: the key saved in TTS WebUI"
            )
        voices_btn = gr.Button("List models and voices")
        voices_json = gr.JSON(label="Models and voices")

    with gr.Row():
        generate_btn = gr.Button("Generate speech", variant="primary")
        stop_btn = gr.Button("Stop after this subtitle")
    log_box = gr.Textbox(label="Progress", lines=8)

    generate_btn.click(
        fn=generate_speech,
        inputs=[
            srt_files,
            output_dir,
            url,
            api_key,
            model,
            voice,
            speed,
            params_text,
            keep_timing,
            gap_seconds,
        ],
        outputs=[log_box],
        api_name="srt_to_speech",
    )
    stop_btn.click(fn=request_stop, inputs=[], outputs=[], api_name="srt_to_speech_stop")
    voices_btn.click(
        fn=list_voices,
        inputs=[url, api_key, model],
        outputs=[voices_json],
        api_name="srt_list_voices",
    )

    with gr.Accordion("Only parse the subtitles to JSON", open=False):
        process_btn = gr.Button("Import & Process SRTs")
        summary_json = gr.JSON(label="Processing Summary")

    process_btn.click(
        fn=multi_srt_import,
        inputs=[srt_files, output_dir],
        outputs=[summary_json],
        api_name="multi_srt_import",
    )


def extension__tts_generation_webui():
    srt_tools_ui()

    return {
        "package_name": "tts_webui_extension.srt_tools",
        "name": "SRT Tools",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.srt_tools@main",
        "description": "Turn multiple SRT subtitle files into speech, one audio file per SRT.",
        "extension_type": "interface",
        "extension_class": "tools",
        "author": "rsxdalv",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/rsxdalv/tts_webui_extension.srt_tools",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.srt_tools",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        with gr.Tab("SRT Tools", id="srt_tools"):
            srt_tools_ui()

    demo.launch(
        server_port=7772,  # Change this port if needed
    )
