# Verification notes

## Verified

- 35 pytest checks passed with Python 3.14 on Windows.
- The local Whisper small checkpoint loaded offline and completed startup warm-up.
- Uvicorn served the microphone test page and health endpoint on port 8001.
- WAV and OGG HTTP smoke tests passed with generated silent clips.
- The browser received real microphone clips on this machine. One 14.22-second
  clip took approximately 2.2 seconds for model inference. This is a timing
  observation, not an accuracy measurement.
- The synthetic evaluation harness ran end to end. It does not establish
  recognition accuracy.
- Raw-only requests skip normalization. The default API retains the
  normalized field for existing integrations.

## Limits

The full pinned Python 3.11 environment has not been verified. The local test
environment used faster-whisper 1.2.1 and CTranslate2 4.7.1. SraVaani's public
model card was checked, but gated weights and inference were not tested.
IndicConformer was skipped. No regional recordings are included, and no
Chennai, Coimbatore or Kanyakumari accuracy score has been measured.

The app uses exact digital-silence detection and ffmpeg conversion. It does
not implement voice activity detection. Nonzero noise can still produce
hallucinated text. Whisper can omit or misrecognize speech, particularly
mixed-language words.

## Before integration

1. Verify the chosen model with actual Tamil and Tanglish recordings offline.
2. Collect consented regional recordings and run the scenarios in `tests/`.
3. Compare raw transcripts against references and check for missing endings.
