import React, { useEffect, useRef, useState } from "react";
import { checkHealth, resetSession, sendChatMessage, sendVoiceMessage } from "./services/api.js";
import ProductCard from "./components/ProductCard.jsx";
import ComparisonView from "./components/ComparisonView.jsx";
import VoiceButton from "./components/VoiceButton.jsx";

function createSessionId() {
  return `sess-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function buildAudioSrc(audio) {
  if (!audio || !audio.available) return null;
  if (audio.audio_url) return audio.audio_url;
  if (audio.audio_base64) {
    const fmt = audio.audio_format || "mp3";
    return `data:audio/${fmt};base64,${audio.audio_base64}`;
  }
  return null;
}

const WELCOME_MSG = {
  id: "welcome",
  role: "assistant",
  text: "Hi! Naan Pallavi, ungaludaiya AI furniture shopping assistant. Unga home-kku correct sofa, bed, dining table, chair, illa wardrobe choose panna help pannuren. Enna furniture venum nu sollunga!",
  products: [],
  comparisonMode: false,
  warnings: [],
  audioSrc: null,
};

export default function App() {
  const [sessionId, setSessionId] = useState(() => createSessionId());
  const [messages, setMessages] = useState([WELCOME_MSG]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorBanner, setErrorBanner] = useState("");
  const [health, setHealth] = useState(null);
  const endRef = useRef(null);
  const audioRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    checkHealth()
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "offline", services: {} }));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  function playAudioAuto(audioSrc) {
    if (!audioSrc) return;
    try {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.currentTime = 0;
      }
      const player = new Audio(audioSrc);
      audioRef.current = player;
      player.play().catch(() => {
        // Ignore browser autoplay restrictions; the inline audio control remains available.
      });
    } catch {
      // Ignore playback errors; text response stays visible.
    }
  }

  function appendAssistantResponse(data, extra = {}) {
    const audioSrc = buildAudioSrc(data.audio);
    setMessages((prev) => [
      ...prev,
      {
        id: `${Date.now()}-a`,
        role: "assistant",
        text: data.assistant_message,
        products: data.products || [],
        comparisonMode: Boolean(data.comparison_mode),
        warnings: data.warnings || [],
        audioSrc,
        ...extra,
      },
    ]);
    if (audioSrc) {
      playAudioAuto(audioSrc);
    }
  }

  async function handleSend(e) {
    e.preventDefault();
    const text = input.trim();
    if (!text || loading) return;

    setErrorBanner("");
    setInput("");
    setMessages((prev) => [...prev, { id: `${Date.now()}-u`, role: "user", text }]);
    setLoading(true);

    try {
      const data = await sendChatMessage({ sessionId, userMessage: text });
      appendAssistantResponse(data);
    } catch (err) {
      setErrorBanner(err.message || "Failed to contact backend.");
    } finally {
      setLoading(false);
    }
  }

  async function handleAudioReady(blob) {
    setErrorBanner("");
    setLoading(true);
    try {
      const data = await sendVoiceMessage({ sessionId, audioBlob: blob });
      if (data.recognized_text) {
        setMessages((prev) => [
          ...prev,
          { id: `${Date.now()}-u-voice`, role: "user", text: data.recognized_text, isVoice: true },
        ]);
      }
      appendAssistantResponse(data);
    } catch (err) {
      setErrorBanner(err.message || "Voice request failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleReset() {
    setErrorBanner("");
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    try {
      await resetSession(sessionId);
    } catch {
      // Ignore if session wasn't created server-side yet
    }
    setSessionId(createSessionId());
    setMessages([WELCOME_MSG]);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>AI Furniture Sales Assistant</h1>
          <p className="subtitle">Tanglish &amp; English • Text + Voice Prototype</p>
        </div>
        <div className="topbar-actions">
          <div className="service-pills">
            <span
              className={`status-pill ${health?.status === "ok" ? "status-ok" : "status-off"}`}
              title="Backend API status"
            >
              {health?.status === "ok" ? "API OK" : health ? "API Offline" : "..."}
            </span>
            {health?.services &&
              [
                ["RAG", health.services.langflow_retrieval],
                ["LLM", health.services.llm],
                ["STT", health.services.stt],
                ["TTS", health.services.tts],
              ].map(([label, svc]) => (
                <span
                  key={label}
                  className={`status-pill ${svc?.status === "ok" ? "status-ok" : "status-warn"}`}
                  title={svc?.detail || svc?.status || "unknown"}
                >
                  {label}: {svc?.status === "ok" ? "ON" : "OFF"}
                </span>
              ))}
          </div>
          <button type="button" className="btn btn-secondary" onClick={handleReset} disabled={loading}>
            New Session
          </button>
        </div>
      </header>

      {errorBanner && <div className="error-banner">{errorBanner}</div>}

      <main className="chat-container">
        <div className="messages">
          {messages.map((msg) => (
            <div key={msg.id} className={`msg-row ${msg.role === "user" ? "row-user" : "row-assistant"}`}>
              <div className={`bubble ${msg.role === "user" ? "bubble-user" : "bubble-assistant"}`}>
                {msg.isVoice && <span className="voice-tag">Recognized speech</span>}
                <p className="msg-text">{msg.text}</p>
                {msg.isVoice && (
                  <button type="button" className="btn btn-secondary" disabled={loading}
                    onClick={() => { setInput(msg.text); inputRef.current?.focus(); }}>
                    Edit and resend
                  </button>
                )}

                {msg.warnings && msg.warnings.length > 0 && (
                  <ul className="msg-warnings">
                    {msg.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                )}

                {msg.comparisonMode && msg.products.length >= 2 && (
                  <ComparisonView products={msg.products} />
                )}

                {msg.products && msg.products.length > 0 && (
                  <div className="product-grid">
                    {msg.products.map((p) => (
                      <ProductCard key={p.product_id} product={p} />
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="msg-row row-assistant">
              <div className="bubble bubble-assistant loading-bubble">Thinking…</div>
            </div>
          )}
          <div ref={endRef} />
        </div>
      </main>

      <form className="composer" onSubmit={handleSend}>
        <input
          ref={inputRef}
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder='Ask in Tanglish or English… e.g. "20k kulla 3 seater sofa venum"'
          disabled={loading}
        />
        <VoiceButton
          disabled={loading}
          onAudioReady={handleAudioReady}
          onError={(msg) => setErrorBanner(msg)}
        />
        <button type="submit" className="btn btn-primary" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}
