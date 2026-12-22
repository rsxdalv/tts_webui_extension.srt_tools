import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from scipy.io import wavfile

from test_parser import import_srt_tools

mod = import_srt_tools()

RATE = 1000
SRT = """1
00:00:01,000 --> 00:00:02,000
one

2
00:00:05,000 --> 00:00:06,000
two
"""


def one_second(text):
    return RATE, np.full(RATE, 100, dtype=np.int16)


def write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return str(path)


def seconds(path):
    rate, audio = wavfile.read(path)
    return len(audio) / rate


def test_parser_drops_markup_and_accepts_common_variants():
    srt = "1\n00:00:01.500 --> 00:00:02.000 X1:10 Y1:20\n{\\an8}<i>Hi</i> <font color=\"#fff\">you</font> <3\n"
    assert mod.parse_srt_content(srt) == [
        {"index": 1, "start": "00:00:01.500", "end": "00:00:02.000", "text": "Hi you <3"}
    ]


def test_read_srt_utf16_and_rejects_other_encodings(tmp_path):
    assert mod.read_srt_file(write(tmp_path / "a.srt", "Grüße", "utf-16")) == "Grüße"
    with pytest.raises(ValueError):
        mod.read_srt_file(write(tmp_path / "b.srt", "Grüße", "cp1252"))


def test_one_wav_per_srt_at_the_subtitle_times(tmp_path):
    paths = [write(tmp_path / "a.srt", SRT), write(tmp_path / "b.srt", SRT)]
    log = list(mod.speak_srt_files(paths, str(tmp_path / "out"), one_second))
    assert seconds(tmp_path / "out" / "a.wav") == 6.0  # the last line starts at 5 s
    assert seconds(tmp_path / "out" / "b.wav") == 6.0
    assert log[-1].startswith("Done: 2 of 2")


def test_fixed_pause_and_no_overwrite(tmp_path):
    paths = [write(tmp_path / "a.srt", SRT)]
    for _ in range(2):
        list(mod.speak_srt_files(paths, str(tmp_path), one_second, False, 0.5))
    assert seconds(tmp_path / "a.wav") == 2.5
    assert seconds(tmp_path / "a (2).wav") == 2.5


def test_long_speech_is_not_overlapped(tmp_path):
    paths = [write(tmp_path / "a.srt", SRT)]
    log = list(mod.speak_srt_files(paths, str(tmp_path), lambda t: (RATE, np.ones(7 * RATE, np.int16))))
    assert seconds(tmp_path / "a.wav") == 15.0
    assert "1 subtitle(s) started late" in log[-2]


@pytest.mark.parametrize("fatal,second_file_made", [(False, True), (True, False)])
def test_failure_keeps_partial_audio(tmp_path, fatal, second_file_made):
    calls = []

    def synthesize(text):
        calls.append(text)
        if len(calls) == 2:
            raise mod.SpeechError("boom", fatal=fatal)
        return one_second(text)

    paths = [write(tmp_path / "a.srt", SRT), write(tmp_path / "b.srt", SRT)]
    log = list(mod.speak_srt_files(paths, str(tmp_path), synthesize))
    assert (tmp_path / "a.partial.wav").exists()
    assert not (tmp_path / "a.wav").exists()
    assert (tmp_path / "b.wav").exists() == second_file_made
    assert any("subtitle 2: boom" in line for line in log)


def test_stop(tmp_path):
    paths = [write(tmp_path / "a.srt", SRT)]
    log = list(mod.speak_srt_files(paths, str(tmp_path), one_second, should_stop=lambda: True))
    assert "stopped" in log[-2]
    assert list(tmp_path.glob("*.wav")) == []


class FakeApi(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeApi.requests.append((self.path, self.headers.get("Authorization"), body))
        if body["model"] == "moved":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/elsewhere")
            self.end_headers()
            return
        if body["model"] == "missing":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "no such model"}}')
            return
        out = io.BytesIO()
        wavfile.write(out, RATE, np.full(RATE, 0.5, dtype=np.float32))  # what the engines send
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out.getvalue())

    def log_message(self, *args):
        pass


@pytest.fixture
def api(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeApi.requests = []
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("OPENAI_PROXY_HOST", url)
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    yield url
    server.shutdown()


def test_request_and_float_wav(api):
    synthesize = mod.make_synthesizer(api + "/v1", "", "kokoro", "af_heart", 1.2, '{"language_id": "de"}')
    rate, audio = synthesize("hello")
    assert (rate, audio.dtype, audio[0]) == (RATE, np.int16, 16383)
    path, auth, body = FakeApi.requests[0]
    assert (path, auth) == ("/v1/audio/speech", "Bearer secret")
    assert body == {
        "model": "kokoro",
        "voice": "af_heart",
        "speed": 1.2,
        "response_format": "wav",
        "params": {"language_id": "de"},
        "input": "hello",
    }


def test_saved_key_stays_with_the_apps_own_address(api, monkeypatch):
    monkeypatch.setenv("OPENAI_PROXY_HOST", "http://127.0.0.1:1")
    mod.make_synthesizer(api, "", "kokoro", "", 1, "")("hello")
    assert FakeApi.requests[0][1] is None


def test_unknown_model_is_fatal(api):
    with pytest.raises(mod.SpeechError, match="no such model") as error:
        mod.make_synthesizer(api, "", "missing", "", 1, "")("hello")
    assert error.value.fatal


def test_redirect_is_not_followed(api):
    with pytest.raises(mod.SpeechError, match="answered 302"):
        mod.make_synthesizer(api, "", "moved", "", 1, "")("hello")


@pytest.mark.parametrize("params", ["{", "[1]"])
def test_bad_params(params):
    with pytest.raises(mod.SpeechError):
        mod.make_synthesizer("", "", "kokoro", "", 1, params)


def test_handler_end_to_end(api, tmp_path):
    paths = [write(tmp_path / "a.srt", SRT)]
    updates = list(
        mod.generate_speech(paths, str(tmp_path / "out"), api, "", "kokoro", "", 1.0, "", True, 0.3)
    )
    assert seconds(tmp_path / "out" / "a.wav") == 6.0
    assert updates[-1].splitlines()[-1].startswith("Done: 1 of 1")
    assert "subtitle 1 of 2" not in updates[-1]
