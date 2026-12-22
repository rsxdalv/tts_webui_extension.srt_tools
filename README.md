# SRT Tools

Turn multiple `.srt` subtitle files into speech with [TTS WebUI](https://github.com/rsxdalv/tts-webui).

## What it does

- Takes several `.srt` files and processes them one after another, one subtitle at a time.
- Sends each subtitle to the OpenAI-compatible speech API (`POST /v1/audio/speech`), so it works with any
  model that API serves.
- Saves one `.wav` per SRT, named after it, in a folder of your choice (default `outputs/srt_speech`).
  An existing file is never replaced: the new one is named `name (2).wav`.
- **Follow subtitle timing** (on by default) starts each subtitle at its time in the SRT, or right after the
  one before when that speech is still running. Turned off, subtitles follow each other with a set pause.
- A file that fails or is stopped keeps the audio made so far as `name.partial.wav`.
- It can also only parse the files to JSON (`index`, `start`, `end`, `text`).

## Usage

1. Install the extension and a text-to-speech model.
2. Start the **OpenAI TTS API** (in TTS WebUI's settings).
3. Open SRT Tools, select the `.srt` files and enter the model, for example `kokoro` or `chatterbox`.
   "List models and voices" shows what the API offers.
4. Click **Generate speech**.

Engine parameters are passed to the model as JSON. Chatterbox Multilingual, for example:

```json
{"model_name": "multilingual", "language_id": "de"}
```

SRT files must be UTF-8 (or UTF-16 with a byte order mark). Styling such as `<i>` or `{\an8}` is not read aloud.

The API address is the one of the app that started the extension, else `http://127.0.0.1:<port>` (7778).
The API key saved in TTS WebUI is used for that address only.

## Development

```bash
pip install -e . gradio pytest
pytest tests
```

Run standalone:

```bash
python tts_webui_extension/srt_tools/main.py
```

## License

MIT License
