#!/usr/bin/env python3
"""
transcribe_and_translate.py

Point this at a video file and walk away. It will:
  1. Extract the audio.
  2. Detect and extract an embedded "forced" subtitle track, if present
     (used for mixed-language videos, e.g. a film mostly in one language
     with a scene in another that the original release already subtitled
     -- see --help below). Its target language is auto-detected from the
     track's own metadata.
  3. Transcribe the primary spoken language locally with faster-whisper.
     The language is auto-detected by default, or you can pin it with
     --source-lang for speed/accuracy. Settings are chosen to (a) avoid
     the repetition/hallucination loop bug and (b) get accurate,
     non-drifting timestamps.
  4. Translate everything to your target language (English by default,
     but any language works -- see --target-lang) with the Claude API,
     cleaning up residual transcription artifacts along the way.
  5. Write <video_name>.srt (target language) and a source-language
     reference .srt next to the video.

Usage:
    python3 transcribe_and_translate.py /path/to/movie.mkv
    python3 transcribe_and_translate.py /path/to/movie.mkv --model medium
    python3 transcribe_and_translate.py /path/to/movie.mkv --source-lang ja --target-lang es
    python3 transcribe_and_translate.py /path/to/movie.mkv --no-forced-track
    python3 transcribe_and_translate.py /path/to/movie.mkv --translate-mode whisper

One-time setup:
    pip3 install faster-whisper anthropic
    brew install ffmpeg          # if you don't already have it
    export ANTHROPIC_API_KEY=sk-ant-...   # only needed for --translate-mode claude (the default)

Notes on the design choices (why it's built this way):
  - condition_on_previous_text=False is the documented fix for Whisper's
    repetition-loop hallucination bug, so we don't need to pre-chop the
    audio into small chunks the way the first (manual) pass did.
  - word_timestamps=True lets us anchor each caption's start time to the
    first word actually spoken (rather than Whisper's coarser segment-level
    guess), which fixes captions appearing several seconds too early.
  - vad_filter=True (Silero VAD) skips silence, further tightening timing
    and reducing hallucinations during quiet passages.
  - Source language defaults to Whisper's own auto-detection; pin it with
    --source-lang if you know it, to save a little time and avoid rare
    misdetections on short/noisy clips.
  - Target language defaults to English but can be anything Claude can
    translate into (--target-lang), since the translation step is just a
    natural-language instruction, not a hardcoded pipeline.
    NOTE: --translate-mode whisper (the offline fallback) can only ever
    produce English -- that's a hard limitation of Whisper's own
    translate task, not something this script can work around.
  - For mixed-language films: rather than trying to auto-detect language
    switches mid-file (unreliable), we lean on the video's own forced
    subtitle track, which already marks exactly where the foreign-language
    dialogue is and gives it a human-quality translation into the primary
    language. We just re-translate that text to the target language and
    tag it with the track's own language (auto-detected from its metadata,
    or override with --forced-track-label), and run Whisper normally on
    everything else.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# --------------------------------------------------------------------------
# Utility: language codes
# --------------------------------------------------------------------------

# Small ISO 639-1/639-2 -> display-name lookup, just for friendlier print
# statements and forced-track auto-labeling. Not exhaustive -- anything
# missing here just falls back to showing the raw code, which Claude and
# faster-whisper both understand fine on their own.
LANG_CODE_TO_NAME = {
    "en": "English", "eng": "English",
    "ru": "Russian", "rus": "Russian",
    "fr": "French", "fre": "French", "fra": "French",
    "es": "Spanish", "spa": "Spanish",
    "de": "German", "ger": "German", "deu": "German",
    "it": "Italian", "ita": "Italian",
    "pt": "Portuguese", "por": "Portuguese",
    "ro": "Romanian", "ron": "Romanian", "rum": "Romanian",
    "ar": "Arabic", "ara": "Arabic",
    "zh": "Chinese", "chi": "Chinese", "zho": "Chinese",
    "ja": "Japanese", "jpn": "Japanese",
    "ko": "Korean", "kor": "Korean",
    "pl": "Polish", "pol": "Polish",
    "uk": "Ukrainian", "ukr": "Ukrainian",
    "nl": "Dutch", "dut": "Dutch", "nld": "Dutch",
    "sv": "Swedish", "swe": "Swedish",
    "tr": "Turkish", "tur": "Turkish",
    "hi": "Hindi", "hin": "Hindi",
    "el": "Greek", "gre": "Greek", "ell": "Greek",
    "he": "Hebrew", "heb": "Hebrew",
    "vi": "Vietnamese", "vie": "Vietnamese",
    "th": "Thai", "tha": "Thai",
}


def lang_display_name(code):
    """Best-effort human-readable name for a language code; falls back to
    the raw code (still perfectly usable in prompts/filenames) if unknown."""
    if not code:
        return None
    return LANG_CODE_TO_NAME.get(code.lower(), code)


# --------------------------------------------------------------------------
# Utility: timestamps
# --------------------------------------------------------------------------

def fmt_srt_time(t: float) -> str:
    if t < 0:
        t = 0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
        if s == 60:
            s = 0
            m += 1
            if m == 60:
                m = 0
                h += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt_time(s: str) -> float:
    m = re.match(r"(\d+):(\d\d):(\d\d)[,.](\d+)", s.strip())
    h, mi, sec, ms = m.groups()
    ms = ms[:3].ljust(3, "0")
    return int(h) * 3600 + int(mi) * 60 + int(sec) + int(ms) / 1000


# --------------------------------------------------------------------------
# Step 1: audio extraction
# --------------------------------------------------------------------------

def extract_audio(video_path: Path, out_wav: Path):
    print(f"[1/5] Extracting audio -> {out_wav.name}")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# --------------------------------------------------------------------------
# Step 2: forced subtitle track (mixed-language support)
# --------------------------------------------------------------------------

def find_forced_subtitle_track(video_path: Path):
    """Return (relative_subtitle_index, info_dict) for a forced subtitle
    stream, or None if none is found."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", str(video_path),
    ]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    sub_streams = [s for s in data["streams"] if s["codec_type"] == "subtitle"]
    for rel_idx, s in enumerate(sub_streams):
        disp = s.get("disposition", {})
        title = (s.get("tags", {}) or {}).get("title", "").lower()
        if disp.get("forced") == 1 or "forced" in title:
            return rel_idx, s
    return None


def extract_forced_track(video_path: Path, rel_idx: int, out_srt: Path):
    print(f"[2/5] Extracting forced subtitle track (stream #{rel_idx}) -> {out_srt.name}")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", f"0:s:{rel_idx}", "-c:s", "srt", str(out_srt),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_srt_file(path: Path):
    content = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", content.strip())
    out = []
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        for i, l in enumerate(lines):
            if "-->" in l:
                start_s, end_s = [x.strip() for x in l.split("-->")]
                text = " ".join(lines[i + 1:]).strip()
                out.append((parse_srt_time(start_s), parse_srt_time(end_s), text))
                break
    return out


# --------------------------------------------------------------------------
# Step 3: transcription
# --------------------------------------------------------------------------

def _progress_printer(interval_sec=15):
    """Returns a callback you can call with (current_time, total_duration) on
    every segment; it only actually prints every `interval_sec` of wall-clock
    time, so long runs give periodic reassurance without flooding the log."""
    state = {"t_start": time.time(), "t_last": time.time()}

    def report(current_time, total_duration, done=False):
        now = time.time()
        if not done and now - state["t_last"] < interval_sec:
            return
        state["t_last"] = now
        elapsed_min = (now - state["t_start"]) / 60
        if total_duration:
            pct = min(100, current_time / total_duration * 100)
            print(f"    ...reached {fmt_srt_time(current_time)} / {fmt_srt_time(total_duration)}"
                  f" ({pct:.0f}%) -- {elapsed_min:.1f} min elapsed so far")
        else:
            print(f"    ...reached {fmt_srt_time(current_time)} -- {elapsed_min:.1f} min elapsed so far")

    return report


def transcribe(audio_path: Path, model_size: str, source_lang, exclude_windows):
    """source_lang may be None to let faster-whisper auto-detect it. Returns
    (captions, detected_lang_code) -- detected_lang_code is Whisper's own
    best guess even if you pinned source_lang explicitly."""
    from faster_whisper import WhisperModel

    print(f"[3/5] Loading faster-whisper model '{model_size}' (this can take a minute the first time)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    if source_lang:
        print("[3/5] Transcribing (progress updates print every ~15s below)...")
    else:
        print("[3/5] Transcribing with auto language detection (progress updates print every ~15s below)...")
    segments, info = model.transcribe(
        str(audio_path),
        language=source_lang,
        task="transcribe",
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,  # avoids the repetition-loop hallucination bug
    )

    detected_lang = getattr(info, "language", None) or source_lang
    if not source_lang:
        prob = getattr(info, "language_probability", None)
        prob_str = f", {prob:.0%} confidence" if prob is not None else ""
        print(f"    ...detected source language: {lang_display_name(detected_lang)} ({detected_lang}{prob_str})")

    total_duration = getattr(info, "duration", None)
    report = _progress_printer()
    captions = []
    for seg in segments:
        words = seg.words or []
        if not words:
            start, end = seg.start, seg.end
        else:
            start, end = words[0].start, words[-1].end

        report(seg.end, total_duration)

        # Skip anything that falls inside a forced-track (foreign language) window --
        # we'll use the forced track's own text for those spans instead.
        if any(ws <= start < we for ws, we, _ in exclude_windows):
            continue

        text = seg.text.strip()
        if text:
            captions.append([start, end, text])

    report(total_duration or 0, total_duration, done=True)
    print(f"    ...transcription pass finished, {len(captions)} lines produced")
    return captions, detected_lang


# --------------------------------------------------------------------------
# Step 4: cleanup (collapse hallucinated repetition runs)
# --------------------------------------------------------------------------

def clean_repetitions(captions):
    def norm(t):
        return re.sub(r"\s+", " ", t.strip().lower())

    cleaned = []
    i, n = 0, len(captions)
    while i < n:
        start, end, text = captions[i]
        j = i + 1
        run = [captions[i]]
        while j < n and norm(captions[j][2]) == norm(text) and norm(text) != "":
            run.append(captions[j])
            j += 1
        if len(run) <= 2:
            cleaned.extend(run)
        else:
            cleaned.append(run[0])
            cleaned.append([run[1][0], run[-1][1], run[1][2]])
        i = j
    return cleaned


# --------------------------------------------------------------------------
# Step 5: translation
# --------------------------------------------------------------------------

def build_translate_system_prompt(target_lang: str, forced_label: str) -> str:
    target_name = lang_display_name(target_lang) or target_lang
    return f"""You are translating movie subtitle lines to natural, colloquial {target_name} for a family watching together. You will receive a JSON array of {{"i": <id>, "text": "<source language text>", "foreign": true|false}} objects.

Rules:
- Call the submit_translations tool exactly once, with one {{"i": <id>, "en": "<translated text>"}} entry per input object, same order, same ids. Do not include any other commentary. (The field is named "en" for historical reasons -- put the {target_name} translation in it regardless of target language.)
- Translate naturally -- prioritize how a person would actually say it in {target_name} over literal word-for-word translation.
- Keep character names consistent across the whole batch.
- The audio was auto-transcribed and sometimes garbled or nonsensical (mis-heard words, impossible phrases). Use context to infer the most likely intended meaning rather than translating nonsense literally. If a line is truly unintelligible noise, render it as a short bracketed description instead, e.g. [indistinct chanting].
- Automatic transcription sometimes hallucinates stock phrases that were never actually said, such as "subtitle editor: ..." / "corrector: ..." credit lines, or "subscribe to the channel". If you see one of these, output an empty string "" for "en" so it gets dropped.
- Non-speech audio cues (music, laughter, gunshot, etc.) should be rendered in {target_name} in brackets, e.g. [music], [gunshot], [laughing].
- If "foreign" is true, the line represents dialogue in a different language than the film's primary language (already given to you pre-translated into the primary language by the film's own forced-subtitle track). Translate it to {target_name} and prefix the result with "[{forced_label}] " (it will already be pre-pended for you if you leave it off, but include it for clarity).
"""


TRANSLATE_TOOL = {
    "name": "submit_translations",
    "description": "Submit the English translations for this batch of subtitle lines.",
    "input_schema": {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {"type": "integer"},
                        "en": {"type": "string"},
                    },
                    "required": ["i", "en"],
                },
            },
        },
        "required": ["translations"],
    },
}


def translate_batch_claude(batch, client, system_prompt, model="claude-sonnet-5", max_retries=2):
    """Translate one batch. Uses tool-use (not raw-text JSON parsing) so the API
    itself guarantees well-formed output -- this is what the old version got
    burned by: a model-emitted unescaped quote/newline inside a translated
    line broke json.loads on the raw text response.

    Retries transient failures a couple of times; if a batch still won't go
    through, it's bisected and each half is retried independently so one bad
    line can't sink the whole batch.
    """
    payload = json.dumps(batch, ensure_ascii=False)
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=8000,
                system=system_prompt,
                tools=[TRANSLATE_TOOL],
                tool_choice={"type": "tool", "name": "submit_translations"},
                messages=[{"role": "user", "content": payload}],
            )
            for block in resp.content:
                if getattr(block, "type", None) == "tool_use" and block.name == "submit_translations":
                    return block.input["translations"]
            raise RuntimeError(
                f"No submit_translations tool_use block found (got: "
                f"{[getattr(b, 'type', b) for b in resp.content]})"
            )
        except Exception as e:
            last_err = e
            print(f"    ...batch of {len(batch)} lines failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
            time.sleep(2)

    if len(batch) > 1:
        mid = len(batch) // 2
        print(f"    ...giving up on retries for this batch of {len(batch)}; splitting in half and retrying each")
        return (translate_batch_claude(batch[:mid], client, system_prompt, model, max_retries)
                + translate_batch_claude(batch[mid:], client, system_prompt, model, max_retries))
    raise last_err


def translate_checkpoint_path_for(video_path: Path) -> Path:
    return video_path.with_suffix("").with_suffix(".translate_checkpoint.json")


def load_translate_checkpoint(video_path: Path, total: int):
    path = translate_checkpoint_path_for(video_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("total") != total:
        print(f"    Translation checkpoint found but line count differs ({data.get('total')} vs {total}) "
              f"-- ignoring it and starting translation fresh.")
        return {}
    results = {int(k): v for k, v in data["results"].items()}
    if results:
        print(f"    Resuming translation from checkpoint -- {len(results)}/{total} lines already done.")
    return results


def save_translate_checkpoint(video_path: Path, results: dict, total: int):
    path = translate_checkpoint_path_for(video_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"total": total, "results": {str(k): v for k, v in results.items()}}, f, ensure_ascii=False)


def translate_all_claude(captions, forced_flags, forced_label, target_lang, video_path: Path, batch_size=100):
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("ANTHROPIC_API_KEY is not set. Export it, or rerun with --translate-mode whisper.")
    client = anthropic.Anthropic(api_key=api_key)

    system_prompt = build_translate_system_prompt(target_lang, forced_label)
    total = len(captions)
    results = load_translate_checkpoint(video_path, total)
    print(f"[4/5] Translating {total} lines to {lang_display_name(target_lang) or target_lang} "
          f"via Claude API (batches of {batch_size})...")
    for start in range(0, total, batch_size):
        chunk_indices = list(range(start, min(start + batch_size, total)))
        missing = [i for i in chunk_indices if i not in results]
        if not missing:
            continue  # this whole batch was already done in a prior run
        batch = [{"i": i, "text": captions[i][2], "foreign": forced_flags[i]} for i in missing]
        try:
            out = translate_batch_claude(batch, client, system_prompt)
        except Exception:
            save_translate_checkpoint(video_path, results, total)
            print(f"    Translation failed on lines {missing[0]}-{missing[-1]}. "
                  f"{len(results)}/{total} lines are saved in the translation checkpoint -- "
                  f"just rerun the exact same command (with --resume, since transcription is also "
                  f"checkpointed) and it will pick up from here instead of starting over.")
            raise
        for item in out:
            results[item["i"]] = item["en"]
        save_translate_checkpoint(video_path, results, total)
        print(f"    ...{min(start + batch_size, total)}/{total}")
    return [results.get(i, "") for i in range(total)]


def translate_all_whisper(audio_path: Path, model_size: str, source_lang, exclude_windows):
    """Fallback: use faster-whisper's own translate task instead of Claude.
    NOTE: Whisper's translate task can only ever produce English -- that's a
    hard limitation of the model itself, not this script. Caller is
    responsible for rejecting --target-lang values other than "en" upstream."""
    from faster_whisper import WhisperModel

    print("[4/5] Translating to English via faster-whisper's built-in translate task "
          "(progress every ~15s below)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(audio_path),
        language=source_lang,
        task="translate",
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    detected_lang = getattr(info, "language", None) or source_lang
    total_duration = getattr(info, "duration", None)
    report = _progress_printer()
    captions = []
    for seg in segments:
        words = seg.words or []
        start, end = (words[0].start, words[-1].end) if words else (seg.start, seg.end)
        report(seg.end, total_duration)
        if any(ws <= start < we for ws, we, _ in exclude_windows):
            continue
        text = seg.text.strip()
        if text:
            captions.append([start, end, text])
    report(total_duration or 0, total_duration, done=True)
    print(f"    ...translation pass finished, {len(captions)} lines produced")
    return captions, detected_lang


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def checkpoint_path_for(video_path: Path) -> Path:
    return video_path.with_suffix("").with_suffix(".checkpoint.json")


def write_checkpoint(video_path: Path, captions, forced_flags, forced_track_label, source_lang, target_lang):
    path = checkpoint_path_for(video_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "forced_track_label": forced_track_label,
            "captions": captions,        # [[start, end, text], ...]
            "forced_flags": forced_flags,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }, f, ensure_ascii=False)
    print(f"    Checkpoint saved -> {path.name} (transcription is safe even if translation fails now)")
    return path


def load_checkpoint(video_path: Path):
    path = checkpoint_path_for(video_path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return (data["captions"], data["forced_flags"], data["forced_track_label"],
            data.get("source_lang"), data.get("target_lang"), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, help="Path to the video file")
    ap.add_argument("--model", default="medium", help="faster-whisper model size: tiny/base/small/medium/large-v3 (default: medium)")
    ap.add_argument("--source-lang", default=None,
                     help="Primary spoken language code, e.g. ru/fr/ja/es (default: auto-detect via Whisper). "
                          "Pinning it is a bit faster and avoids rare misdetections on short/noisy clips.")
    ap.add_argument("--target-lang", default="en",
                     help="Language code to translate into, e.g. en/es/ro/de (default: en). "
                          "Only used with --translate-mode claude -- the whisper fallback can only produce English.")
    ap.add_argument("--translate-mode", choices=["claude", "whisper"], default="claude",
                     help="How to produce the translated text (default: claude)")
    ap.add_argument("--no-forced-track", action="store_true", help="Ignore any embedded forced subtitle track")
    ap.add_argument("--forced-track-label", default=None,
                     help="Label to prefix forced-track lines with. Default: auto-detected from the track's "
                          "own language metadata (falls back to \"Secondary\" if that's not available).")
    ap.add_argument("--resume", action="store_true",
                     help="Skip audio extraction and transcription entirely and resume from a previously "
                          "saved <video>.checkpoint.json (written automatically after every successful "
                          "transcription pass). Use this if a run failed during translation.")
    args = ap.parse_args()

    if args.translate_mode == "whisper" and args.target_lang != "en":
        sys.exit(f"--translate-mode whisper can only produce English (Whisper's own translate task is "
                  f"English-only). You asked for --target-lang {args.target_lang} -- drop --target-lang, "
                  f"or use --translate-mode claude (the default) instead.")

    video_path = args.video.resolve()
    if not video_path.exists():
        sys.exit(f"File not found: {video_path}")

    target_lang = args.target_lang

    if args.resume:
        loaded = load_checkpoint(video_path)
        if loaded is None:
            sys.exit(f"--resume given but no checkpoint found at {checkpoint_path_for(video_path)}")
        all_captions, forced_flags, forced_track_label, source_lang, cp_target_lang, cp_path = loaded
        print(f"[3/5] Resuming from checkpoint {cp_path.name} -- skipping audio extraction and transcription.")
        # The checkpoint remembers what target language the transcription-time decisions (forced-track
        # label, etc.) were made for; keep using it so a resumed run stays internally consistent.
        if cp_target_lang:
            target_lang = cp_target_lang
    else:
        source_lang = args.source_lang  # may be None -> auto-detect inside transcribe()/translate_all_whisper()
        forced_track_label = args.forced_track_label

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            audio_path = tmp / "audio.wav"
            extract_audio(video_path, audio_path)

            exclude_windows = []      # (start, end, text) from forced track, to exclude from main pass
            forced_captions = []      # captions to inject, already in source-of-forced-track language
            if not args.no_forced_track:
                found = find_forced_subtitle_track(video_path)
                if found:
                    rel_idx, info = found
                    if forced_track_label is None:
                        track_lang_code = (info.get("tags", {}) or {}).get("language")
                        forced_track_label = lang_display_name(track_lang_code) or "Secondary"
                    forced_srt = tmp / "forced.srt"
                    try:
                        extract_forced_track(video_path, rel_idx, forced_srt)
                        forced_entries = parse_srt_file(forced_srt)
                        exclude_windows = forced_entries
                        forced_captions = [[s, e, t] for s, e, t in forced_entries]
                        print(f"    Found forced subtitle track with {len(forced_entries)} lines -- "
                              f"will tag these as [{forced_track_label}].")
                    except subprocess.CalledProcessError:
                        print("    Found a forced track but couldn't extract it as SRT; ignoring it.")
                else:
                    print("[2/5] No forced subtitle track found; transcribing everything normally.")
            if forced_track_label is None:
                forced_track_label = "Secondary"  # unused unless a forced track shows up later, but keep it defined

            if args.translate_mode == "whisper":
                if forced_captions:
                    print(f"    NOTE: --translate-mode whisper can't translate the forced track's text\n"
                          f"    (Whisper only translates audio, not text) -- those {len(forced_captions)} "
                          f"[{forced_track_label}] lines will stay in the original language.\n"
                          f"    Use --translate-mode claude if you want them in {lang_display_name(target_lang)} too.")
                main_captions, source_lang = translate_all_whisper(audio_path, args.model, source_lang, exclude_windows)
                all_captions = clean_repetitions(sorted(main_captions + forced_captions, key=lambda c: c[0]))
                forced_set = {(s, e, t) for s, e, t in forced_captions}
                forced_flags = [tuple(c) in forced_set for c in all_captions]
                # whisper mode already produced final English text directly -- write and exit early.
                write_output_files(video_path, source_lang, target_lang, all_captions, [c[2] for c in all_captions])
                return
            else:
                main_captions, source_lang = transcribe(audio_path, args.model, source_lang, exclude_windows)
                all_captions = sorted(main_captions + forced_captions, key=lambda c: c[0])
                all_captions = clean_repetitions(all_captions)
                forced_set = {(s, e, t) for s, e, t in forced_captions}
                forced_flags = [tuple(c) in forced_set for c in all_captions]

            # Transcription is done and expensive -- checkpoint it to disk before risking the
            # network-dependent translation step (this is what a --resume run reloads).
            write_checkpoint(video_path, all_captions, forced_flags, forced_track_label, source_lang, target_lang)
            # Also write the source-language SRT now, so you have *something* usable even if
            # translation fails.
            write_source_srt(video_path, source_lang, all_captions)

    # tag forced text so the model knows to prefix it, in case our own prefixing below is skipped
    translated = translate_all_claude(all_captions, forced_flags, forced_track_label, target_lang, video_path)

    final = []
    for i, text in enumerate(translated):
        if forced_flags[i] and text and not text.startswith(f"[{forced_track_label}]"):
            text = f"[{forced_track_label}] {text}"
        final.append(text)

    write_output_files(video_path, source_lang, target_lang, all_captions, final)


def write_source_srt(video_path: Path, source_lang, captions):
    lang_tag = source_lang or "src"
    src_srt_path = video_path.with_suffix("").with_suffix(f".{lang_tag}.srt")
    with open(src_srt_path, "w", encoding="utf-8") as f:
        k = 1
        for (start, end, text) in captions:
            f.write(f"{k}\n{fmt_srt_time(start)} --> {fmt_srt_time(end)}\n{text}\n\n")
            k += 1
    return src_srt_path


def write_output_files(video_path: Path, source_lang, target_lang, captions, final_text):
    src_srt_path = write_source_srt(video_path, source_lang, captions)

    # Plain "<video>.srt" for English (the conventional "default" name most players look
    # for); an explicit language-tagged name for anything else, so multiple target-language
    # runs against the same video don't clobber each other.
    if target_lang == "en":
        out_srt_path = video_path.with_suffix(".srt")
    else:
        out_srt_path = video_path.with_suffix("").with_suffix(f".{target_lang}.srt")

    with open(out_srt_path, "w", encoding="utf-8") as f:
        k = 1
        for (start, end, _), text in zip(captions, final_text):
            if not text.strip():
                continue
            f.write(f"{k}\n{fmt_srt_time(start)} --> {fmt_srt_time(end)}\n{text}\n\n")
            k += 1

    cp = checkpoint_path_for(video_path)
    if cp.exists():
        cp.unlink()
    tcp = translate_checkpoint_path_for(video_path)
    if tcp.exists():
        tcp.unlink()

    print(f"[5/5] Done.\n  {lang_display_name(target_lang) or target_lang} subtitles: {out_srt_path}\n"
          f"  Source-language reference: {src_srt_path}")


if __name__ == "__main__":
    main()
