import { view } from "./viewer";
import React, { useEffect, useRef, useState } from "react";
import { Mic, PhoneOff, Volume2, VolumeX, ArrowUp } from "lucide-react";

// One utterance at a time prevents the speaker feeding back into the microphone.
export function VoiceCall({ close, ask, waiting, latest }) {
  const initial = useRef(latest?.id);
  const connected = true;
  const silence = () => {
    speech?.cancel();
    setSpeaking(false);
  };

  const recognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;
  const [listening, setListening] = useState(false),
    [error, setError] = useState(""),
    [line, setLine] = useState(""),
    [speaker, setSpeaker] = useState(true),
    [speaking, setSpeaking] = useState(false),
    [elapsed, setElapsed] = useState(0);
  const mic = useRef(null),
    dialog = useRef(null),
    last = useRef(latest?.id);
  const speech = window.speechSynthesis;
  useEffect(() => {
    dialog.current.showModal();
    const start = Date.now(),
      timer = setInterval(
        () => setElapsed(Math.floor((Date.now() - start) / 1000)),
        1000,
      );
    return () => {
      clearInterval(timer);
      const rec = mic.current;
      mic.current = null;
      rec?.abort();
      speech?.cancel();
    };
  }, []);
  const reply = latest?.r;
  const words =
    latest?.id === initial.current
      ? ""
      : reply?.status === "introduction"
        ? reply.text
        : reply?.status === "answered"
          ? reply.claims.map((c) => c.text).join(" ")
          : reply?.status === "insufficient"
            ? "I couldn't find enough evidence in the guidelines."
            : reply?.status === "error"
              ? "I couldn't complete that search. Please try again."
              : "";
  useEffect(() => {
    if (!words || last.current === latest.id || waiting) return;
    last.current = latest.id;
    if (!speaker) return;
    if (!speech) return;
    const voice = new SpeechSynthesisUtterance(words);
    voice.lang =
      navigator.language.startsWith("de") &&
      /\b(der|die|das|und|ist)\b/i.test(words)
        ? "de-DE"
        : "en-US";
    voice.onend = voice.onerror = () => setSpeaking(false);
    setSpeaking(true);
    speech.speak(voice);
  }, [words, waiting, speaker, latest?.id]);
  function listen() {
    if (mic.current) {
      mic.current.stop();
      return;
    }
    silence();
    setError("");
    try {
      const r = new recognition();
      mic.current = r;
      r.lang = navigator.language || "en-US";
      r.onresult = (e) => {
        if (mic.current === r)
          setLine(e.results[0][0].transcript.slice(0, 3000));
      };
      r.onend = () => {
        if (mic.current === r) {
          mic.current = null;
          setListening(false);
        }
      };
      r.onerror = (e) => {
        if (mic.current === r)
          setError(
            e.error === "not-allowed"
              ? "Microphone permission denied. You can type instead."
              : "No speech detected. Try again or type below.",
          );
      };
      setListening(true);
      r.start();
    } catch {
      mic.current = null;
      setListening(false);
      setError("Microphone unavailable. You can type instead.");
    }
  }
  return (
    <dialog
      className="voiceRoom"
      ref={dialog}
      onCancel={close}
      aria-label="Call CardioCite"
    >
      <div className="duration">
        CardioCite {Math.floor(elapsed / 60)}:
        {String(elapsed % 60).padStart(2, "0")}
      </div>
      <div className={"voiceMark" + (speaking || listening ? " active" : "")}>
        <img src="/mark.svg" alt="" width="68" />
      </div>
      <h2 aria-live="polite">
        {!connected
          ? "Video call"
          : listening
            ? "Listening…"
            : waiting
              ? "Checking guidelines…"
              : speaking
                ? "Speaking…"
                : "Talk to CardioCite"}
      </h2>
      <p className="captions">
        {!connected
          ? "Up to five minutes. Your questions use the same guideline search as chat."
          : error ||
            (waiting ? latest?.q : words) ||
            "Ask a question by voice or keyboard. Your answers and sources stay in the chat."}
      </p>
      {connected &&
        reply?.status === "answered" &&
        words &&
        latest.id !== initial.current && (
          <button
            className="callSource"
            onClick={() =>
              view(latest, reply.claims[0].pages[0], reply.claims[0], true)
            }
          >
            Open source in guideline
          </button>
        )}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (connected && !waiting && !listening && line.trim()) {
            silence();
            setError("");
            ask(line.trim());
            setLine("");
          }
        }}
      >
        <input
          aria-label="Call transcript"
          maxLength={3000}
          placeholder="Review or type your question"
          value={line}
          onChange={(e) => setLine(e.target.value)}
        />
        <button
          aria-label="Send question"
          disabled={!connected || !line.trim() || waiting || listening}
        >
          <ArrowUp />
        </button>
      </form>
      <small>
        {recognition
          ? "Your browser may process voice online. Review before sending."
          : "Voice input unavailable in this browser."}{" "}
        Do not share patient data.
      </small>
      <div className="callControls">
        <button
          aria-label={listening ? "Stop recording" : "Speak"}
          aria-pressed={listening}
          disabled={!connected || !recognition || waiting}
          onClick={listen}
        >
          <Mic />
        </button>
        <button className="hang" aria-label="End call" onClick={close}>
          <PhoneOff />
        </button>
        <button
          aria-label="Read answers aloud"
          aria-pressed={speaker}
          disabled={!speech}
          onClick={() => {
            silence();
            setSpeaker(!speaker);
          }}
        >
          {speaker && speech ? <Volume2 /> : <VolumeX />}
        </button>
      </div>
    </dialog>
  );
}
