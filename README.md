# transcribe_and_translate.py

Point this at a video file and walk away. It extracts the audio, transcribes
the spoken dialogue locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
translates it with the Claude API, and writes ready-to-use `.srt` subtitle
files next to the video -- in whatever source and target language you need.

```
python3 transcribe_and_translate.py "/path/to/Movie.mkv"
```

That's it. No language flags required -- the source language is
auto-detected, and English is the default translation target.

## Why this exists

Off-the-shelf subtitle generators tend to get three things wrong for real
movies: they hallucinate repeated phrases during silence or music, their
timestamps drift a few seconds off from actual speech, and they fall apart
on films that mix two languages (e.g. a scene in a language other than the
film's primary one, which often already has a "forced" subtitle track baked
into the file). This script exists to fix all three:

- **No repetition-loop hallucinations.** Whisper has a well-documented bug
  where it gets stuck repeating a phrase during silence or unclear audio.
  Setting `condition_on_previous_text=False` is the documented fix, and a
  post-processing pass ([`clean_repetitions`](transcribe_and_translate.py))
  collapses any runs that still slip through.
- **Accurate, non-drifting timestamps.** `word_timestamps=True` anchors each
  caption to the first word actually spoken, instead of Whisper's coarser
  segment-level guess, which otherwise tends to show captions a beat early.
  `vad_filter=True` (Silero VAD) further tightens timing by skipping silence.
- **Mixed-language films just work.** Rather than trying to auto-detect
  language switches mid-file (unreliable), the script looks for the video's
  own embedded "forced" subtitle track -- present on many releases exactly
  to mark where a second language appears -- and uses its precise timing and
  its own translation instead of asking Whisper to transcribe speech it
  was never tuned for. The track's language is auto-detected from its own
  metadata and used to tag those lines (e.g. `[French] ...`).

## What makes it resilient (not just accurate)

The two slow, expensive steps -- transcription (minutes to hours locally)
and translation (many API calls) -- are checkpointed independently:

- **Transcription checkpoint** (`<video>.checkpoint.json`): written the
  moment transcription finishes, before translation starts. If translation
  fails for any reason, rerun with `--resume` and it skips straight back to
  translation -- no need to re-transcribe.
- **Translation checkpoint** (`<video>.translate_checkpoint.json`): updated
  after every batch of translated lines. If a batch fails (a bad API
  response, a network hiccup, etc.), only that batch is lost -- rerunning
  the same command picks up from the last completed batch instead of
  starting translation over from line 1.
- **Structured output, not regex-parsed JSON.** Translation batches are
  requested via Claude's tool-use (forced function-call) API rather than
  "please reply with a JSON array," which used to be a real failure mode:
  a translated line containing an unescaped quote or line break could
  produce technically-invalid JSON and crash the whole batch. Tool-use
  makes the API itself responsible for well-formed output.
- Both checkpoints are deleted automatically once a run finishes cleanly.

## One-time setup

```bash
# ffmpeg, if you don't already have it
brew install ffmpeg

# Python packages
pip3 install faster-whisper anthropic

# Your Anthropic API key (get one at https://console.anthropic.com/settings/keys)
# Add this to your ~/.zshrc (or ~/.bash_profile) so it persists across terminal sessions:
export ANTHROPIC_API_KEY="sk-ant-...your key..."
```

## Usage examples

```bash
# Simplest case: auto-detect source language, translate to English
python3 transcribe_and_translate.py "/path/to/Movie.mkv"

# Pin the source language (a bit faster, avoids rare misdetection)
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --source-lang ja

# Translate to a language other than English
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --target-lang ro

# Both source and target
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --source-lang es --target-lang de

# Larger, more accurate model (slower on CPU)
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --model large-v3

# Skip the Claude API entirely (free, fully offline, English-only, a bit more literal)
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --translate-mode whisper

# A run failed partway through -- just rerun with --resume
python3 transcribe_and_translate.py "/path/to/Movie.mkv" --resume
```

Output filenames: `Movie.srt` for an English target (the name most players
look for by default), or `Movie.<target-lang>.srt` for anything else, plus
`Movie.<source-lang>.srt` as a reference in the original language.

## Options

| Flag | Default | What it does |
|---|---|---|
| `--model` | `medium` | faster-whisper model size: `tiny`/`base`/`small`/`medium`/`large-v3`. Bigger = more accurate, slower on CPU. |
| `--source-lang` | auto-detect | Pin the spoken language code (`ru`, `fr`, `ja`, ...) instead of letting Whisper detect it. |
| `--target-lang` | `en` | Language to translate into. Any language Claude can translate into works. |
| `--translate-mode` | `claude` | `claude` (best quality, costs a few cents per movie, needs `ANTHROPIC_API_KEY`) or `whisper` (free, offline, English-only, more literal). |
| `--no-forced-track` | off | Skip the mixed-language handling; transcribe everything as `--source-lang`. |
| `--forced-track-label` | auto-detect | Override the auto-detected label used to tag forced-track lines, e.g. `--forced-track-label French`. |
| `--resume` | off | Skip audio extraction and transcription; resume from a saved checkpoint after a failed run. |

## Limitations

- `--translate-mode whisper` can only ever produce English output -- that's
  a hard limitation of Whisper's own `translate` task, not something this
  script works around. Use `--translate-mode claude` (the default) for any
  other target language.
- Forced-track detection relies on the video file actually having one
  (`disposition.forced` or a "forced" title on a subtitle stream via
  `ffprobe`). Not all releases include this, even for genuinely
  mixed-language films.
- CPU-only inference (`device="cpu"`); a feature-length film with the
  `medium` model takes a while. There's no GPU path built in.

## Attribution

Built by Tiberius with Claude as a pair-programmer (design discussion,
implementation, and debugging, including tracking down and fixing a
JSON-parsing crash and adding the checkpoint/resume system described above).
