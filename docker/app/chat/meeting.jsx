import React, { useEffect, useRef, useState } from "react";
import {
  Mic,
  MicOff,
  Video,
  VideoOff,
  PhoneOff,
  Volume2,
  VolumeX,
  BookOpen,
  AudioLines,
  X,
  Hand,
  ChevronLeft,
  ChevronRight,
  Maximize,
  Minimize,
} from "lucide-react";
import { createPortal } from "react-dom";
import { Avatar } from "./video";
import { view } from "./viewer";

function stop(stream) {
  stream?.getTracks().forEach((t) => t.stop());
}
const micOptions = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
};
const clock = (n) => Math.floor(n / 60) + ":" + String(n % 60).padStart(2, "0");
export function Meeting({ close, waiting, ask, previous, newChat }) {
  const callView = useRef(),
    ownsFullscreen = useRef(false),
    preview = useRef(),
    avatar = useRef(null),
    meter = useRef(),
    ctx = useRef(),
    now = useRef({}),
    alive = useRef(true);
  const [retry, reload] = useState(0);
  const [fullscreen, setFullscreen] = useState(!!document.fullscreenElement);
  const [failed, setFailed] = useState(false);
  // Full-window layout works even when native fullscreen is unavailable.
  // Request the root so the original guideline viewer stays visible above us.
  async function toggleFullscreen() {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (document.fullscreenEnabled) {
        ownsFullscreen.current = true;
        await document.documentElement.requestFullscreen();
        if (!alive.current && document.fullscreenElement)
          await document.exitFullscreen();
      }
    } catch {
      ownsFullscreen.current = false;
    }
  }
  const [devices, setDevices] = useState([]),
    [mic, setMic] = useState(""),
    [cam, setCam] = useState(""),
    [audio, setAudio] = useState(null),
    [camera, setCamera] = useState(null);
  const [joined, join] = useState(false),
    [ready, connect] = useState(false),
    [muted, mute] = useState(false),
    [silent, silence] = useState(false),
    [lang, setLang] = useState(
      navigator.language?.startsWith("de") ? "de" : "en",
    ),
    [error, warn] = useState(""),
    [fresh, setFresh] = useState(false),
    [elapsed, time] = useState(0);
  const [speech, setSpeech] = useState(""),
    [board, display] = useState(null),
    [position, focus] = useState(0),
    [hidden, hide] = useState(true);
  const initialParent = useRef(previous?.key);
  function interrupt() {
    avatar.current?.stop();
    setSpeech(false);
  }
  function readyChange(value) {
    connect(value);
    if (value) time(0);
  }
  useEffect(() => {
    const workspace = document.getElementById("workspace");
    const returnFocus = document.activeElement;
    workspace.inert = true;
    callView.current.focus({ preventScroll: true });
    const sync = () => {
      if (!document.fullscreenElement) ownsFullscreen.current = false;
      setFullscreen(!!document.fullscreenElement);
    };
    document.addEventListener("fullscreenchange", sync);
    const dispose = () => {
      alive.current = false;
      ctx.current?.close();
      stop(now.current.audio);
      stop(now.current.camera);
    };
    window.addEventListener("pagehide", dispose);
    return () => {
      window.removeEventListener("pagehide", dispose);
      document.removeEventListener("fullscreenchange", sync);
      if (ownsFullscreen.current && document.fullscreenElement)
        document.exitFullscreen().catch(() => {});
      workspace.inert = false;
      returnFocus?.focus?.({ preventScroll: true });
      dispose();
    };
  }, []);
  useEffect(() => {
    let cancelled = false,
      stream;
    setAudio(null);
    async function prepare() {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { ...micOptions, ...(mic ? { deviceId: { exact: mic } } : {}) },
      });
      if (cancelled) return stop(stream);
      setAudio(stream);
      warn("");
      stream.getAudioTracks()[0].onended = () => {
        setAudio(null);
        warn("Microphone disconnected. Rejoin to select another device.");
      };
      const list = await navigator.mediaDevices.enumerateDevices();
      if (!cancelled) setDevices(list);
    }
    prepare().catch(() => {
      if (!cancelled)
        warn("Allow microphone access in your browser and retry.");
    });
    return () => {
      cancelled = true;
      stop(stream);
    };
  }, [mic, retry]);
  useEffect(() => {
    let cancelled = false,
      stream;
    setCamera(null);
    if (cam === "off") return;
    async function prepare() {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 960 },
          ...(cam ? { deviceId: { exact: cam } } : { facingMode: "user" }),
        },
      });
      if (cancelled) return stop(stream);
      setCamera(stream);
      const list = await navigator.mediaDevices.enumerateDevices();
      if (!cancelled) setDevices(list);
    }
    prepare().catch(() => {
      if (!cancelled) setCam("off");
    });
    return () => {
      cancelled = true;
      stop(stream);
    };
  }, [cam]);
  useEffect(() => {
    if (preview.current) preview.current.srcObject = camera;
  }, [camera, joined]);
  useEffect(() => {
    if (!ready) return;
    const t = setInterval(() => time((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [ready]);
  // Keep the transcript in chat. During a call each original page appears once.
  const claims = board?.r.claims || [];
  const pages = [...new Set(claims.flatMap(c => c.pages || []))]
    .filter(id => board.r.sources?.[id]);
  const pid = pages[position];
  const claim = claims.find(c => c.pages?.includes(pid));
  const hasPages = ready && !!pid;
  const boardOpen = Boolean(hasPages && !hidden);
  // Spoken display commands stay inside this call. No model HTML or arbitrary URLs.
  function show(index) {
    hide(false);
    focus(Math.max(0, Math.min(pages.length - 1, index)));
  }
  // The PAL chooses when to call the tool. Medical content is always the
  // validated harness answer, returned directly to Tavus TTS.
  async function tool(name, args) {
    if (name === "cardiocite_screen_v1") {
      if (args.action === "clear") hide(true);
      else if (["show", "next", "previous"].includes(args.action))
        show(
          position +
            (args.action === "next" ? 1 : args.action === "previous" ? -1 : 0),
        );
      return board ? "Panel updated." : "No sources available.";
    }
    const q = args?.question;
    if (
      name !== "cardiocite_guidelines_v1" ||
      typeof q !== "string" ||
      !q.trim() ||
      q.length > 3000 ||
      waiting
    )
      return;
    warn("");
    display(null);
    hide(true);
    focus(0);
    const turn = await ask(q.trim());
    if (!alive.current || !turn) return;
    const r = turn.r;
    if (r.status === "answered") {
      display(turn);
      hide(false);
      focus(0);
      return r.claims.map((c) => c.text).join(" ");
    }
    if (r.status === "introduction") return r.text;
    if (r.status === "insufficient")
      return (
        r.fallback ||
        (lang === "de"
          ? "In den Leitlinien habe ich dafür keine ausreichenden Belege gefunden."
          : "I couldn't find enough evidence in the guidelines.")
      );
  }
  function follow(text) {
    const normalized = text.toLowerCase();
    const idx = claims.findIndex((c) =>
      normalized.includes(c.text.slice(0, 45).toLowerCase()),
    );
    if (idx >= 0) {
      const match = pages.findIndex(id => claims[idx].pages.includes(id));
      if (match >= 0 && !claims[idx].pages.includes(pid)) focus(match);
    }
  }
  now.current = { audio, camera };
  useEffect(() => {
    if (!audio || !window.AudioContext) return;
    ctx.current ??= new AudioContext();
    const c = ctx.current;
    c.resume().catch(() => {});
    const src = c.createMediaStreamSource(audio),
      analyser = c.createAnalyser();
    src.connect(analyser);
    const buf = new Float32Array(512);
    const tick = setInterval(() => {
      analyser.getFloatTimeDomainData(buf);
      const level = Math.min(
        1,
        Math.sqrt(buf.reduce((v, n) => v + n * n, 0) / buf.length) * 12,
      );
      if (meter.current)
        meter.current.style.transform = "scaleX(" + level + ")";
    }, 90);
    return () => {
      clearInterval(tick);
      src.disconnect();
      analyser.disconnect();
    };
  }, [audio]);
  useEffect(() => {
    audio?.getAudioTracks().forEach((t) => (t.enabled = !muted));
  }, [muted, audio]);
  function start() {
    if (!document.fullscreenElement) void toggleFullscreen();
    if (fresh) newChat();
    else if (previous) {
      display(previous);
    }
    warn("");
    join(true);
  }
  const status = failed
    ? "Not connected"
    : !ready
      ? "Connecting…"
      : waiting
        ? "Checking guidelines…"
        : speech
          ? "Luna is speaking"
          : muted
            ? "Microphone off"
            : "Listening";
  const choices = (kind) =>
    devices
      .filter((d) => d.kind === kind && d.deviceId)
      .map((d, i) => (
        <option key={d.deviceId} value={d.deviceId}>
          {d.label || "Device " + (i + 1)}
        </option>
      ));
  return createPortal(
    <section
      ref={callView}
      tabIndex={-1}
      onKeyDown={(e) => {
        if (!joined && e.key === "Escape") close();
      }}
      className={
        "meeting videoRoom" +
        (joined ? " inCall" : " preCall") +
        (boardOpen ? " withBoard" : "")
      }
      aria-label="Video call with Luna"
    >
      <header>
        <img
          className="portrait"
          src="/mark.svg"
          width="32"
          height="32"
          alt=""
        />
        Luna <span>{ready ? clock(elapsed) : "Video call"}</span>
        <div className="meetTools">
          {hasPages && (
            <button
              className="sourceToggle"
              aria-label="Guidelines"
              aria-expanded={boardOpen}
              onClick={() => hide(!hidden)}
            >
              <BookOpen /> <span>Guidelines</span>
            </button>
          )}
          {document.fullscreenEnabled && (
            <button
              aria-label={fullscreen ? "Exit full screen" : "Full screen"}
              onClick={toggleFullscreen}
            >
              {fullscreen ? <Minimize /> : <Maximize />}
            </button>
          )}
          <button aria-label="Close call" onClick={close}>
            <X />
          </button>
        </div>
      </header>
      <div className="meetGrid">
        <div className="meetStage">
          {joined && (
            <Avatar
              session={avatar}
              onReady={readyChange}
              onFailure={setFailed}
              onSpeaking={setSpeech}
              micOff={muted}
              input={audio}
              camera={camera}
              lang={lang}
              parent={fresh ? undefined : initialParent.current}
              onTool={tool}
              onWords={follow}
              onFinish={close}
              muted={silent}
            />
          )}
          <div className={joined ? "selfView" : "previewView"}>
            <video muted playsInline autoPlay ref={preview} hidden={!camera} />
            {!camera && <VideoOff />}
            <span>You</span>
          </div>
        </div>
        {!joined ? (
          <aside className="meetSetup">
            <h2>Ready to join?</h2>
            <p>
              Speak naturally. Luna will show the original pages when she cites
              a guideline.
            </p>
            <label>
              <Mic /> Microphone
              <select
                aria-label="Microphone"
                value={mic}
                onChange={(e) => setMic(e.target.value)}
              >
                <option value="">System microphone</option>
                {choices("audioinput")}
              </select>
            </label>
            <label>
              <Video /> Camera
              <select
                aria-label="Camera"
                value={cam}
                onChange={(e) => setCam(e.target.value)}
              >
                <option value="">Default camera</option>
                {choices("videoinput")}
                <option value="off">Camera off</option>
              </select>
            </label>
            <label>
              <AudioLines /> Spoken language
              <select value={lang} onChange={(e) => setLang(e.target.value)}>
                <option value="en">English</option>
                <option value="de">Deutsch</option>
              </select>
            </label>
            {initialParent.current && (
              <label>
                Conversation
                <select
                  aria-label="Conversation"
                  value={fresh ? "new" : "current"}
                  onChange={(e) => setFresh(e.target.value === "new")}
                >
                  <option value="current">Continue current chat</option>
                  <option value="new">Start a new chat</option>
                </select>
              </label>
            )}
            <small>
              Tavus and Daily receive your microphone and enabled camera. Tavus
              receives up to 2,000 characters of earlier questions if you
              continue a chat. Please keep patient details private.
            </small>
            {error && (
              <p role="alert">
                {error}{" "}
                <button onClick={() => reload((v) => v + 1)}>Retry</button>
              </p>
            )}
            <button
              className="joinCall"
              disabled={!audio || waiting}
              onClick={start}
            >
              Join call
            </button>
          </aside>
        ) : (
          boardOpen && (
            <aside className="meetBoard" aria-label="Guideline sources">
              <div className="boardTitle">
                <BookOpen />
                Guidelines
                <button aria-label="Hide guidelines" onClick={() => hide(true)}>
                  <X />
                </button>
              </div>
              <button
                key={board.key + pid}
                className="sourceHead callPage"
                aria-label={"Open original page " + board.r.sources[pid].sheet}
                onClick={() => view(board, pid, claim, true)}
              >
                <img
                  src={"/result/" + encodeURIComponent(board.key) + "/" + encodeURIComponent(pid)}
                  alt={"PDF " + board.r.sources[pid].sheet}
                />
                <Maximize aria-hidden="true" />
              </button>
              <div className="boardNav">
                {pages.length > 1 && (
                  <button aria-label="Previous page" disabled={!position}
                    onClick={() => show(position - 1)}><ChevronLeft /></button>
                )}
                <span aria-live="polite">
                  PDF {board.r.sources[pid].sheet}
                  {pages.length > 1 && <small>{position + 1} / {pages.length}</small>}
                </span>
                {pages.length > 1 && (
                  <button aria-label="Next page" disabled={position === pages.length - 1}
                    onClick={() => show(position + 1)}><ChevronRight /></button>
                )}
              </div>
            </aside>
          )
        )}
      </div>
      <footer>
        <div className="meetStatus" role="status">
          {joined
            ? error || status
            : audio
              ? "Check your microphone"
              : "Waiting for microphone"}
          <div>
            <i ref={meter} />
          </div>
        </div>
        <div className="meetActions">
          <button
            aria-label={muted ? "Unmute" : "Mute"}
            aria-pressed={muted}
            onClick={() => {
              mute(!muted);
            }}
          >
            {muted ? <MicOff /> : <Mic />}
          </button>
          <button
            aria-label="Toggle camera"
            aria-pressed={cam === "off"}
            onClick={() => setCam(cam === "off" ? "" : "off")}
          >
            {cam === "off" ? <VideoOff /> : <Video />}
          </button>
          {joined && (
            <button
              aria-label="Toggle speaker"
              aria-pressed={silent}
              onClick={() => silence(!silent)}
            >
              {silent ? <VolumeX /> : <Volume2 />}
            </button>
          )}
          {speech && (
            <button aria-label="Interrupt Luna" onClick={interrupt}>
              <Hand />
            </button>
          )}
          <button className="hang" aria-label="End call" onClick={close}>
            <PhoneOff />
          </button>
        </div>
        <span>Up to 5 minutes</span>
      </footer>
    </section>,
    document.body,
  );
}
