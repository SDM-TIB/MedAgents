import { JSDOM } from "jsdom";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const web = (f) => readFileSync("../web/" + f, "utf8");
const dom = new JSDOM(web("index.html"), {
  url: "https://demo.test/",
  runScripts: "outside-only",
  pretendToBeVisual: true,
});
const w = dom.window;
const $ = (s) => w.document.querySelector(s);
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
w.ResizeObserver = class {
  observe() {}
  disconnect() {}
  unobserve() {}
};
w.matchMedia = () => ({ matches: false });
w.HTMLElement.prototype.scrollIntoView = () => {};
w.HTMLElement.prototype.scrollTo = () => {};
w.HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
w.HTMLDialogElement.prototype.close = function () {
  this.open = false;
};
w.confirm = () => assert.fail("Unexpected native confirmation");
const questions = [];
let auth = false,
  phase = "off";
const activity = [
  { tool: "search_corpus", hits: 8 },
  { tool: "skill", name: "writing-for-experts" },
  { tool: "read_page", image: true },
];
w.fetch = async (url, options) => {
  const data = options.body ? JSON.parse(options.body) : {};
  let result;
  if (url === "/health") result = { authenticated: auth };
  else if (["/login", "/session"].includes(url)) {
    auth = true;
    result = { ok: true };
  } else if (url === "/agent") {
    if (data.action === "start") phase = "loading";
    result = { phase };
  } else if (url === "/ask") {
    questions.push(data);
    result = { id: String(questions.length) };
  } else if (url.endsWith("mode=text"))
    result = { text: "One exact quote here" };
  else if (url.includes("?mode=focus")) result={
    marks:[[.1,.2,.3,.03],[.1,.24,.25,.03]],selected:1,column:null,
    regions:[{kind:"figure",label:"Figure 1",box:[.1,.1,.8,.5],columns:[]},
    {kind:"table",label:"Table 2",box:[.1,.1,.8,.8],columns:[[.1,.1,.4,.8],[.5,.1,.4,.8]]}]
  };
  else if (url.startsWith("/result/")) {
    result = url.includes("starting-")
      ? { status: "reading", activity }
      : {
          status: "answered",
          activity,
          claims: [
            {
              text: "Answer",
              pages: ["p1"],
              passages: {
                p1: {
                  quote:
                    questions.length === 2
                      ? "<tr><th rowspan=5>Test</th></tr>"
                      : "exact quote",
                  why: "Reason",
                },
              },
            },
          ],
          sources: { p1: { title: "Test source", sheet: 1 } },
        };
    if (questions.at(-1)?.question === "Voice question" && result.status==="answered") {
      result.claims[0].pages=["p1","p2","p1"];
      result.sources.p2={title:"Another guideline",sheet:12};
    }
    if (questions.at(-1)?.question==="Okay beeindrucke mich mal") result.example="Wie unterscheiden sich zwei Messverfahren?";
    if(result.status==="answered" && questions.at(-1)?.question==="Compare two findings"){
      result.claims.push({...result.claims[0],text:"Second finding"});
      result.visual="Compare";
    }
    if (questions.at(-1)?.question === "Visualize the recommendation classes" && result.status === "answered") {
      result.claims[0].text = "Class I (Level A)";
      result.claims.push({...result.claims[0],text:"Class IIb (Level C)"});
    }
    if (questions.length === 1 && result.status === "answered") {
      if (url.includes("reading-")) {
        await pause(85);
        result.status = "writing";
      } else {
        assert(url.endsWith("writing-3-1"));
        await pause(140);
      }
    } else if (result.status === "answered") await pause(180);
  } else throw Error(url);
  return { ok: true, json: async () => result };
};
if (process.env.MOCK_VIDEO) {
  const { build } = await import("esbuild");
  const built = await build({
    entryPoints: ["main.jsx"],
    bundle: true,
    jsx: "automatic",
    write: false,
    outfile: "out.js",
    external: ["/sky.svg"],
    plugins: [
      {
        name: "mock-daily",
        setup(b) {
          b.onResolve({ filter: /^@daily-co\/daily-js$/ }, () => ({
            path: "fake",
            namespace: "test",
          }));
          b.onLoad({ filter: /.*/, namespace: "test" }, () => ({
            contents: "export default window.testDaily",
          }));
        },
      },
    ],
  });
  w.MediaStream = class {};
  w.document.fullscreenEnabled = true;
  w.document.documentElement.requestFullscreen = async () => {
    w.document.fullscreenElement = w.document.documentElement;
    w.document.dispatchEvent(new w.Event("fullscreenchange"));
  };
  w.document.exitFullscreen = async () => {
    w.document.fullscreenElement = null;
    w.document.dispatchEvent(new w.Event("fullscreenchange"));
  };
  w.navigator.mediaDevices = {
    getUserMedia: async (opts) => {
      const t = {
        kind: opts.audio ? "audio" : "video",
        stop() {
          w.stopped = (w.stopped || 0) + 1;
        },
      };
      return {
        getTracks: () => [t],
        getAudioTracks: () => [t],
        getVideoTracks: () => [t],
      };
    },
    enumerateDevices: async () => [
      { kind: "audioinput", label: "USB mic", deviceId: "usb" },
      { kind: "videoinput", label: "FaceTime", deviceId: "cam" },
    ],
  };
  w.HTMLMediaElement.prototype.play = async () => {};
  w.testDaily = {
    createCallObject: ({ audioSource, videoSource, dailyConfig }) => {
      assert.equal(dailyConfig.avoidEval,true);
      assert.equal(audioSource.kind, "audio");
      assert.equal(videoSource.kind, "video");
      const events = (w.events = {});
      return {
        on: (name, fn) => (events[name] = fn),
        async load() { w.dailyLoaded=true; },
        async join() {
          events["track-started"]({
            track: { kind: "video" },
            participant: { local: false, session_id:"remote" },
          });
        },
        participants: () => ({}),
        sendAppMessage: (msg) => w.sent.push(msg),
        async destroy() {
          w.destroyed = true;
        },
      };
    },
  };
  w.sent = [];
  const fetchBefore = w.fetch;
  w.fetch = async (url, options) => {
    if (url !== "/video") return fetchBefore(url, options);
    const { action } = JSON.parse(options.body);
    assert(w.dailyLoaded);
    if (action === "end") {w.ended = true; w.endedReason=JSON.parse(options.body).reason;}
    else if (w.videoError) return {ok:false,status:w.videoError};
    else w.room = JSON.parse(options.body);
    return {
      ok: true,
      json: async () => ({
        seconds: 300,
        url: "https://room.daily.co/test",
        token: "test",
        id: "test",
      }),
    };
  };
  w.eval(built.outputFiles.find((f) => f.path.endsWith("out.js")).text);
} else w.eval(web("app.js"));
await pause(80);
if ($("#pass")) $("#pass").value = "example";
$("#signin button").click();
await pause(100);
assert($(".launch"));
assert(!$(".compose"));
phase = "ready";
w.document.dispatchEvent(new w.Event("visibilitychange"));
await pause(100);
assert($(".rail"));
$(".videoBtn").click();
await pause(60);
assert($(".joinCall"));
assert($(".videoRoom video"));
assert($("body > section.meeting"));
assert(!$(".meetBoard") && !$("dialog.meeting"));
assert($("#workspace").inert);
assert(!$(".videoRoom input"));
$(".hang").click();
await pause(40);
assert(!$(".audioBtn") && !$(".power"));
assert(!$("#workspace").inert);
assert($(".contact").textContent.includes("Luna"));
assert($(".portrait").src.endsWith("mark.svg"));
assert.equal(questions.length, 0);
$(".suggestions button").click();
await pause(30);
$(".compose button").click();
await pause(90);
assert.equal(w.document.querySelectorAll(".toolTop").length, 3);
$(".toolTop").click();
await pause(40);
assert($(".toolBody").textContent.includes("search_corpus"));
await pause(48);
assert($(".statement .cite") && !$(".replyActions"));
await pause(140);
assert(!$(".quote") && !$(".sourceStrip"));
assert($(".citedTail .cite"));
$(".evidenceList summary").click();
await pause(20);
$(".sourceHead").click();
assert($("#viewer").open);
assert(!$("#image").hidden);
assert($("#image").src.endsWith("/result/1/p1"));
$("#viewer .x").click();
$(".statement .prose").click();
await pause(45);
assert($(".sourcePane .callPage") && $(".selectedQuote"));
assert(!$("#viewer").open);
const sourceImage = $(".sourcePane img");
Object.defineProperties(sourceImage,{naturalWidth:{value:1000},naturalHeight:{value:1400}});
sourceImage.dispatchEvent(new w.Event("load"));
await pause(45);
assert.equal(w.document.querySelectorAll(".sourcePane .pageOverlay rect").length,2);
// Simulated DOM bounds let us check the connector independently of fonts.
let tailY = 185;
$(".selectedQuote .citedTail").getBoundingClientRect=()=>({top:tailY,right:520,width:48,height:20});
$(".chatStream").getBoundingClientRect=()=>({top:80,bottom:600});
$(".sourcePane").getBoundingClientRect=()=>({left:600});
$(".sourcePane .pageSurface").getBoundingClientRect=()=>({left:628,top:140,bottom:580,right:940});
$(".sourcePane .pageOverlay rect").getBoundingClientRect=()=>({left:658,top:240,height:12});
const scrollStream=async()=>{$(".chatStream").dispatchEvent(new w.Event("scroll"));await pause(45)};
await scrollStream();
assert.equal($(".citationWire circle").getAttribute("cy"),"195");
assert.equal($(".citationWire circle:last-child").getAttribute("cy"),"246");
tailY=110;await scrollStream();
assert.equal($(".citationWire circle").getAttribute("cy"),"120");
tailY=5;await scrollStream();assert(!$(".citationWire"));
$(".sourcePane .originalLink").click();
assert($("#viewer").open && !$("#image").hidden);
assert(!$("#ocr") && !$("#transcript") && !$("#found") && !$("#context"));
$("#zoom").click();
assert($("#image").classList.contains("big"));
$("#viewer .x").click();
$(".sourcePane header button").click();
await pause(30);
assert(!$(".sourcePane"));
function type(text) {
  const input = $(".compose textarea");
  Object.getOwnPropertyDescriptor(
    w.HTMLTextAreaElement.prototype,
    "value",
  ).set.call(input, text);
  input.dispatchEvent(new w.Event("input", { bubbles: true }));
}
if (process.env.MOCK_VIDEO) {
  $(".videoBtn").click();
  await pause(50);
  assert($(".meetSetup").textContent.includes("USB mic"));
  $(".joinCall").click();
  await pause(90);
  assert($(".aiTag"));
  assert.equal(w.document.fullscreenElement,w.document.documentElement);
  w.events["participant-left"]({participant:{session_id:"other"}});
  w.events["participant-left"]({participant:{session_id:"remote"},reason:"hidden"});
  await pause(40);
  assert($(".aiTag"));
  assert(!$(".meetBoard"));
  assert.equal($(".sourceToggle").getAttribute("aria-expanded"),"false");
  assert($(".selfView video").srcObject);
  assert.equal(w.room.parent, "1");
  assert.equal(w.sent.length, 0);
  w.tool = (id, name, args, room = "test") =>
    w.events["app-message"]({
      data: {
        conversation_id: room,
        event_type: "conversation.tool_call",
        properties: { name, tool_call_id: id, arguments: JSON.stringify(args) },
      },
    });
  w.tool(
    "other",
    "cardiocite_guidelines_v1",
    { question: "wrong room" },
    "another",
  );
  for (let i = 0; i < 2; i++)
    w.tool("a", "cardiocite_guidelines_v1", { question: "Voice question" });
  await pause(100);
  assert(!$(".meetBoard") && !$(".sourceToggle"));
  await pause(270);
  assert($(".meetBoard .sourceHead"));
  assert.equal(questions.length, 2);
  assert.equal(questions[1].question, "Voice question");
  assert.equal(w.sent.length, 1);
  assert.equal(w.sent[0].event_type, "conversation.tool_result");
  assert.equal(w.sent[0].properties.tool_call_id, "a");
  assert.equal(w.sent[0].properties.output, "Answer");
  w.tool("b", "cardiocite_screen_v1", { action: "clear" });
  await pause(40);
  assert(!$(".meetBoard"));
  w.tool("c", "cardiocite_screen_v1", { action: "show" });
  await pause(40);
  assert($(".meetBoard .sourceHead"));
  assert(!$(".meetBoard .quote"));
  assert(!$(".meetBoard").textContent.includes("Voice question"));
  assert(!$(".meetBoard").textContent.includes("Answer"));
  assert($(".meetBoard .callPage img").src.endsWith("/result/2/p1"));
  const cards = w.document.querySelectorAll(".pagePanel");
  assert.equal(cards.length,2);
  assert(cards[1].querySelector(".originalLink").textContent.includes("PDF 12"));
  cards[1].querySelector(".originalLink").click();
  assert($("#image").src.endsWith("/result/2/p2"));
  $("#viewer .x").click();
  const img = $(".callPage img");
  Object.defineProperties(img,{naturalWidth:{value:1000},naturalHeight:{value:1400}});
  img.dispatchEvent(new w.Event("load"));
  await pause(40);
  assert.equal(w.document.querySelectorAll(".pageOverlay rect").length,2);
  cards[0].querySelector(".detailZoom").click();await pause(30);
  assert(cards[0].querySelector(".pageSurface.enlarged .pageOverlay"));
  assert(!cards[1].querySelector(".pageSurface.enlarged"));
  cards[0].querySelector(".detailZoom").click();await pause(30);
  const select = $(".focusChoices select");
  function pick(value) {select.value=value;select.dispatchEvent(new w.Event("change",{bubbles:true}));}
  pick("0:0");await pause(30);
  assert.equal($(".pageOverlay rect").getAttribute("width"),"800");
  pick("1:1");await pause(30);
  $(".focusColumns button:last-child").click();await pause(30);
  assert.equal($(".pageOverlay rect").getAttribute("x"),"500");
  pick("page");await pause(30);assert(!$(".pageOverlay"));
  assert.equal(cards[1].querySelector("select").value,"text");
  $(".boardTitle button").click();
  await pause(40);
  assert(!$(".meetBoard"));
  $(".sourceToggle").click();
  await pause(40);
  $(".meetBoard .sourceHead").click();
  assert($("#image").src.endsWith("/result/2/p1"));
  $("#viewer .x").click();
  $(".hang").click();
  await pause(70);
  assert(w.destroyed && w.ended && w.stopped >= 4);
  assert.equal(w.endedReason,"user");
  assert(!w.document.fullscreenElement);
  w.videoError=429;
  $(".videoBtn").click();await pause(50);
  $(".joinCall").click();await pause(80);
  assert($(".videoLobby [role=alert]").textContent.includes("limit"));
  assert(!$(".meetStatus").textContent.includes("Connecting") && !$(".meetBoard"));
  w.videoError=null;
  $(".callRetry button").click();await pause(90);
  assert($(".aiTag") && !$(".meetBoard"));
  $(".hang").click();await pause(50);
} else {
  type("What about children?");
  await pause(40);
  $(".compose button").click();
}
await pause(270);
assert.equal(questions[1].parent, "1");
assert(!$(".gridScroll") && !$(".quote"));
assert(!$(".chatStream").textContent.includes("<tr>"));
w.document.querySelectorAll(".cite")[1].click();
await pause(40);
assert($(".sourcePane") && !$("#viewer").open);
if ($(".sourcePane nav")) {
  $(".sourcePane nav button:last-child").click();await pause(35);
  assert($(".sourcePane img").src.endsWith("/result/2/p2"));
  $(".sourcePane nav button:first-child").click();await pause(35);
}
$(".sourcePane .originalLink").click();
assert($("#image").src.endsWith("/result/2/p1"));
$("#viewer .x").click();
assert.equal(w.document.querySelectorAll(".pair").length, 2);
$(".newChat").click();
await pause(60);
assert($(".welcome"));
assert.equal(w.document.querySelectorAll(".thread").length, 1);
$(".thread:not(.chosen) button").click();
await pause(40);
assert.equal(w.document.querySelectorAll(".pair").length, 2);
type("Zeig mir das anschaulich");
await pause(40);
$(".compose button").click();
await pause(130);
assert.equal(questions.length, 2);
assert($(".visualAid .openOriginal"));
assert(![...w.document.querySelectorAll(".pair")].at(-1).querySelector(".statement"));
$(".visualAid").closest(".pair").querySelector(".switchView").click();
await pause(45);
assert(!$(".visualAid"));
[...w.document.querySelectorAll(".switchView")].at(-1).click();
await pause(45);
assert($(".visualAid"));
$(".visualAid .openOriginal").click();
assert($("#image").src.endsWith("/result/2/p1"));
$("#viewer .x").click();
assert.equal($(".brandText").textContent, "CardioCite");
$(".chosen .delete").click();
await pause(30);
assert($(".deleteDialog").open);
$(".deleteActions button").click();
await pause(30);
assert(!$(".deleteDialog").open && $(".chosen"));
$(".chosen .delete").click();
await pause(30);
$(".removeChat").click();
await pause(40);
assert.equal(w.document.querySelectorAll(".thread").length, 0);
for (const q of ["hey", "Erkläre mir die guidelines über das herz"]) {
  type(q);
  await pause(30);
  $(".compose button").click();
  await pause(60);
  assert($(".topicPills button"));
  assert.equal(questions.length, 2);
}
type("Who are you?");
await pause(40);
$(".compose button").click();
await pause(80);
assert(
  w.document
    .querySelectorAll(".response")[2]
    .textContent.includes("Scientific Data Management"),
);
assert.equal(questions.length, 2);
if (process.env.MOCK_VIDEO) {
  type("Test a previous thread");
  await pause(40);
  $(".compose button").click();
  await pause(320);
  $(".videoBtn").click();
  await pause(80);
  const choice = $(".meetSetup [aria-label=Conversation]");
  choice.value = "new";
  choice.dispatchEvent(new w.Event("change", { bubbles: true }));
  await pause(50);
  $(".joinCall").click();
  await pause(110);
  assert.equal(w.room.parent, undefined);
  w.tool("n", "cardiocite_guidelines_v1", { question: "New question" });
  await pause(340);
  assert.equal(questions.length, 4);
  assert.equal(questions[3].parent, undefined);
  w.tool("f", "cardiocite_guidelines_v1", { question: "New follow-up" });
  await pause(340);
  assert.equal(questions[4].parent, "4");
  $(".hang").click();
  await pause(70);
}
$(".newChat").click();await pause(50);
type("Compare two findings");await pause(30);$(".compose button").click();await pause(330);
assert.equal(w.document.querySelectorAll(".aidPair .aidSheet").length,2);
assert.equal(w.document.querySelectorAll(".aidPair .openOriginal").length,2);
$(".searchChats").click();await pause(40);
const search=$(".chatFinder input");
assert($(".chatFinder").open);assert.equal(w.document.activeElement,search);
function enterQuery(value){Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype,"value").set.call(search,value);search.dispatchEvent(new w.Event("input",{bubbles:true}));}
enterQuery("zzzznomatch");await pause(40);assert(!$(".match"));
enterQuery("scientific data management");await pause(40);assert($(".match mark"));
search.dispatchEvent(new w.KeyboardEvent("keydown",{key:"Enter",bubbles:true}));await pause(60);
assert(!$(".chatFinder").open);assert($(".chosen").textContent.includes("hey"));
$(".newChat").click();await pause(50);
type("Was kannst du?");await pause(35);$(".compose button").click();await pause(60);
assert($(".lunaIntro").textContent.includes("Überrasch mich"));
type("Okay beeindrucke mich mal");await pause(35);$(".compose button").click();await pause(340);
assert.equal(questions.at(-1).question,"Okay beeindrucke mich mal");
assert.equal(questions.at(-1).chat,true);
assert.equal(questions.at(-1).locale,"de");
assert.equal(questions.at(-1).localTurns[0].question,"Was kannst du?");
assert.equal(questions.at(-1).parent,undefined);
assert($(".chatStream").textContent.includes("Wie unterscheiden sich zwei Messverfahren?"));
assert($(".cite"));
$(".newChat").click();await pause(50);
type("Visualize the recommendation classes");await pause(40);
$(".compose button").click();await pause(350);
assert(!$(".statement"));
assert.equal($(".aidTags b").textContent,"Class I");
$(".aidNav button:last-child").click();await pause(40);
assert.equal($(".aidTags b").textContent,"Class IIb");
assert($(".openOriginal"));
w.close();
console.log(
  "Chat, live tools, original pages, follow-ups, sidebar and deletion passed",
);
