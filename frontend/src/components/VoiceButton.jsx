import React, { useRef, useState } from "react";

export default function VoiceButton({ disabled, onAudioReady, onError }) {
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);

  async function startRecording() {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        onError("Microphone recording is not supported in this browser.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) chunksRef.current.push(event.data);
      };

      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (blob.size > 0) {
          onAudioReady(blob);
        } else {
          onError("Recorded audio was empty. Please try again.");
        }
      };

      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
    } catch (err) {
      onError(`Could not access microphone: ${err.message}`);
    }
  }

  function stopRecording() {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setRecording(false);
  }

  return (
    <button
      type="button"
      className={recording ? "btn btn-mic recording" : "btn btn-mic"}
      disabled={disabled}
      onClick={recording ? stopRecording : startRecording}
      title={recording ? "Stop recording and send" : "Record voice message"}
    >
      {recording ? "■ Stop" : "🎤 Voice"}
    </button>
  );
}
