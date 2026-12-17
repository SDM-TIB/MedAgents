import React, { useEffect, useRef, useState } from "react";
import { Video, LoaderCircle, Volume2 } from "lucide-react";
import { api } from "./viewer";

// Do not display provider payloads, room URLs or credentials in call errors.
const callErrors = {
  401: "Your session expired. Return to chat and reload the page.",
  403: "Video calls are unavailable on this network.",
  409: "Another call may still be closing. Wait a few seconds and try again.",
  429: "The call limit has been reached. Please try again later.",
  502: "The video service could not open a room. Please try again later.",
  503: "Video calling is currently unavailable. You can continue in chat.",
  504: "The video service took too long to respond. Please try again.",
};
function end(handle, reason = "user") {
  return fetch("/video", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    keepalive: true,
    body: JSON.stringify({ action: "end", handle, reason }),
  }).catch(() => {});
}
export function Avatar({
  session,
  onReady,
  onFailure,
  onFinish,
  onSpeaking,
  muted,
  micOff,
  input,
  camera,
  lang,
  parent,
  onTool,
  onWords,
}) {
  const callbacks = useRef();
  callbacks.current = { onTool, onWords };
  const media = useRef();
  media.current = { input, camera, micOff };
  useEffect(() => {
    session.current?.client.setLocalAudio(!micOff);
  }, [micOff]);
  useEffect(() => {
    const client = session.current?.client;
    if (!client) return;
    const track = camera?.getVideoTracks()[0] || false;
    client
      .setInputDevicesAsync({ videoSource: track })
      .then(() => client.setLocalVideo(!!track))
      .catch(() => client.setLocalVideo(false));
  }, [camera]);
  const screen = useRef(),
    audio = useRef(),
    [phase, setPhase] = useState("connecting"),
    [reason, setReason] = useState(""),
    [blocked, setBlocked] = useState(false);
  const [round, begin] = useState(1);
  useEffect(() => {
    if (!round) return;
    let stopped = false,
      client,
      room,
      timer,
      timeout,
      disconnectTimer,
      roomRequested = false,
      remoteSession,
      step = "sdk_error";
    const handle = crypto.randomUUID();
    function shutdown(reason = "user") {
      if (stopped) return;
      stopped = true;
      session.current = null;
      clearTimeout(timer);
      clearTimeout(disconnectTimer);
      clearTimeout(timeout);
      if (client) void client.destroy().catch(() => {});
      if (roomRequested) void end(handle, reason);
    }
    function fail(error, code = step) {
      if (!stopped) {
        shutdown(code);
        onReady(false);
        onFailure(true);
        setBlocked(false);
        const explanation = {
          timeout:
            "Luna did not connect in time. Check your connection and try again.",
          media_error:
            "Check your microphone permissions, then return to chat and rejoin.",
          participant_left:
            "Luna left the call. You can reconnect or continue in chat.",
          left_meeting:
            "The video session ended. You can reconnect or continue in chat.",
          sdk_error: room
            ? "Your browser lost the video connection. Check your network and try again."
            : "Your browser couldn’t start the call. Check that WebRTC and Daily are allowed on this site.",
          join_error:
            "The video room couldn’t connect. Check your network and try again.",
        };
        setReason(callErrors[error?.message] || explanation[code]);
        onSpeaking(false);
        setPhase("error");
      }
    }
    async function connect() {
      setPhase("connecting");
      onFailure(false);
      timeout = setTimeout(() => fail(null, "timeout"), 60000);
      const { default: Daily } = await import("@daily-co/daily-js");
      if (stopped) return;
      // Check WebRTC and load Daily before allocating a metered avatar room.
      const mic = media.current.input?.getAudioTracks()[0];
      if (!mic || mic.readyState === "ended") return fail(null, "media_error");
      client = Daily.createCallObject({
        // Daily defaults to Function(bundle), which a strict script-src blocks.
        // Load the versioned script directly from the allowed Daily origin.
        dailyConfig: { avoidEval: true },
        audioSource: mic,
        videoSource: media.current.camera?.getVideoTracks()[0] || false,
      });
      client.on("error", (err) => fail(err, "sdk_error"));
      await client.load();
      if (stopped) return;
      step = "join_error";
      roomRequested = true;
      room = await api("/video", { action: "start", handle, lang, parent });
      if (stopped) {
        void end(handle);
        return;
      }
      timer = setTimeout(() => {
        shutdown("timeout");
        onFinish();
      }, room.seconds * 1000);
      const attach = (track, participant) => {
        if (
          stopped ||
          !track ||
          !participant ||
          participant.local ||
          track.readyState === "ended"
        )
          return;
        if (track.kind === "video") {
          clearTimeout(disconnectTimer);
          remoteSession = participant.session_id;
        }
        const el = track.kind === "video" ? screen.current : audio.current;
        if (!el) return;
        el.srcObject = new MediaStream([track]);
        el.play().catch(() => {
          if (!stopped && track.kind === "audio") setBlocked(true);
        });
        if (track.kind === "video" && !session.current) {
          clearTimeout(timeout);
          session.current = {
            client,
            stop: () =>
              client.sendAppMessage(
                {
                  message_type: "conversation",
                  event_type: "conversation.interrupt",
                  conversation_id: room.id,
                },
                "*",
              ),
          };
          setPhase("live");
          onReady(true);
        }
      };
      client.on("track-started", (ev) => {
        attach(ev.track, ev.participant);
      });
      // Pair every PAL tool invocation with exactly one response in this room.
      // No model-supplied URLs, chat IDs or executable instructions are accepted.
      const seen = new Set();
      let turn = Promise.resolve();
      client.on("app-message", ({ data }) => {
        if (stopped || !data || data.conversation_id !== room.id) return;
        const props = data.properties || {};
        if (data.event_type === "conversation.tool_call") {
          const { tool_call_id: id, name } = props;
          if (typeof id !== "string" || !id || id.length > 200 || seen.has(id))
            return;
          seen.add(id);
          turn = turn
            .then(async () => {
              if (stopped) return;
              const fallback =
                lang === "de"
                  ? "Die vollständige Antwort ist im Chat verfügbar."
                  : "Please see the full answer in the chat.";
              const error =
                lang === "de"
                  ? "Die Suche ist gerade nicht verfügbar."
                  : "The search is unavailable right now.";
              let output = error;
              try {
                const args =
                  typeof props.arguments === "string"
                    ? JSON.parse(props.arguments)
                    : props.arguments;
                output = (await callbacks.current.onTool(name, args)) || error;
              } catch {}
              if (stopped) return;
              const reply = {
                message_type: "conversation",
                event_type: "conversation.tool_result",
                conversation_id: room.id,
                properties: { tool_call_id: id, status: "success", output },
              };
              // The Interaction Protocol drops data messages above 4 KiB.
              if (new Blob([JSON.stringify(reply)]).size > 3860)
                reply.properties.output = fallback;
              client.sendAppMessage(reply, "*");
              await new Promise((resolve) => setTimeout(resolve, 0));
            })
            .catch(fail);
          return;
        }
        if (props.role === "pal" || props.role === "replica") {
          if (typeof props.speech === "string")
            callbacks.current.onWords(props.speech);
        }
        if (
          data.event_type?.includes("replica.") ||
          data.properties?.role === "pal"
        ) {
          if (data.event_type?.endsWith("started_speaking")) onSpeaking(true);
          if (data.event_type?.endsWith("stopped_speaking")) onSpeaking(false);
        }
      });
      client.on("left-meeting", () => fail(null, "left_meeting"));
      client.on("participant-left", ({ participant, reason }) => {
        // Hidden participants and prejoin transitions do not end a live call.
        if (
          stopped ||
          !remoteSession ||
          participant?.session_id !== remoteSession ||
          reason === "hidden"
        )
          return;
        clearTimeout(disconnectTimer);
        disconnectTimer = setTimeout(
          () => fail(null, "participant_left"),
          5000,
        );
      });
      await client.join({
        url: room.url,
        token: room.token,
        startAudioOff: media.current.micOff,
        startVideoOff: !media.current.camera,
      });
      if (stopped) return;
      for (const p of Object.values(client.participants())) {
        if (!p.local) {
          attach(p.tracks?.video?.track, p);
          attach(p.tracks?.audio?.track, p);
        }
      }
    }
    const pageExit = () => shutdown();
    window.addEventListener("pagehide", pageExit);
    connect().catch(fail);
    return () => {
      window.removeEventListener("pagehide", pageExit);
      shutdown();
    };
  }, [round]);
  return (
    <div className="videoTile">
      <video
        ref={screen}
        muted
        autoPlay
        playsInline
        aria-label="Luna AI avatar"
      />
      <audio ref={audio} muted={muted} autoPlay />
      {phase !== "live" && (
        <div className="videoLobby">
          {phase === "connecting" ? (
            <>
              <LoaderCircle className="spin" />
              Connecting to Luna…
            </>
          ) : (
            <>
              <img width="48" src="/mark.svg" className="portrait" alt="" />
              <strong>Couldn’t connect to Luna</strong>
              <span role="alert">{reason}</span>
              <div className="callRetry">
                <button onClick={() => begin((n) => n + 1)}>
                  <Video /> Retry video
                </button>
                <button onClick={onFinish}>Back to chat</button>
              </div>
            </>
          )}
        </div>
      )}
      {phase === "live" && <div className="aiTag">AI avatar by Tavus</div>}
      {blocked && (
        <button
          className="enableAudio"
          onClick={() =>
            audio.current
              .play()
              .then(() => setBlocked(false))
              .catch(() => {})
          }
        >
          <Volume2 />
          Enable sound
        </button>
      )}
    </div>
  );
}
