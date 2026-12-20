const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8001").replace(/\/$/, "");

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function sendChatMessage({ sessionId, userMessage, language }) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      user_message: userMessage,
      language: language || null,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Chat request failed (${res.status})`);
  }
  return res.json();
}

export async function sendVoiceMessage({ sessionId, audioBlob, language }) {
  const form = new FormData();
  form.append("session_id", sessionId);
  form.append("audio", audioBlob, "recording.webm");
  if (language) form.append("language", language);

  const res = await fetch(`${API_BASE}/voice`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Voice request failed (${res.status})`);
  }
  return res.json();
}

export async function resetSession(sessionId) {
  const res = await fetch(`${API_BASE}/session/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`Reset failed (${res.status})`);
  return res.json();
}
