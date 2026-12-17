// Only answer conversational turns locally. Whole-message matches keep a real
// question after a greeting, or a specific clinical qualifier, on the evidence path.
function clean(q) {
  return String(q ?? "")
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[’']/gu, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

function german(q, turns = []) {
  for (const text of [
    q,
    ...turns
      .slice(-3)
      .reverse()
      .map((t) => t.q),
  ]) {
    const s = clean(text);
    if (
      /[äöüß]|\b(hallo|moin|servus|guten|mal|mich|gib|du|wer|wie|was|wo|ich|ist|es|die|dem|der|das|mein|mir|bitte|auch|zeig|herz\w*|kardiologie|leitlinien?|danke|dank|und|bei|vorhofflimmern|blutdruck|wetter|hilfe|warum|welche\w*)\b/u.test(
        s,
      )
    )
      return true;
    if (
      /\b(hello|hi there|what|who|my|you|how|where|why|thank|thanks|help|please|the|is|heart|cardiology|guidelines?|and|weather)\b/u.test(
        s,
      )
    )
      return false;
  }
  return globalThis.navigator?.language?.startsWith("de") ?? false;
}

function intent(q) {
  const s = clean(q)
    .replace(
      /^(?:hey+|hi+|hello|hallo|moin|servus|guten (?:tag|morgen|abend)|good (?:morning|evening|afternoon))(?: luna)? /u,
      "",
    )
    .replace(/^luna /, "")
    .replace(/ (?:luna|please|bitte)$/, "");
  if (
    /^(?:hey+|hi+|hello|hello there|hi there|there|hallo|moin|servus|guten (?:tag|morgen|abend)|good (?:morning|evening|afternoon)|luna|are you there|bist du da|test)$/u.test(
      s,
    )
  )
    return "hello";
  if (
    /^(?:who are you|whats your name|what is your name|who (?:made|developed|built) you|what is (?:cardiocite|luna)|what can you do|can you help me|help|hilfe|wer bist du|wie heißt du|wer hat dich (?:entwickelt|gebaut)|was ist (?:cardiocite|luna)|was kannst du|kannst du mir helfen)$/u.test(
      s,
    )
  )
    return "about";
  if (
    /^(?:how are you(?: doing)?|hows it going|wie gehts(?: dir)?|wie geht es dir|alles gut)$/u.test(
      s,
    )
  )
    return "smalltalk";
  if (
    /^(?:thanks(?: a lot)?|thank you(?: very much)?|danke(?: schön| dir| sehr)?|vielen dank|dankeschön)$/u.test(
      s,
    )
  )
    return "thanks";
  if (/^(?:bye|goodbye|tschüss|auf wiedersehen)$/u.test(s)) return "bye";
  if (
    /^(?:what(?:s| is) the weather(?: like)?|tell me a joke|whats the time|what time is it|wie ist das wetter|wie viel uhr ist es|erzähl(?:e)? mir einen witz)(?: today| heute)?$/u.test(
      s,
    )
  )
    return "scope";
  const topic = s
    .replace(/^(?:can you |could you |kannst du |bitte |please )/u, "")
    .replace(
      /^(?:erkläre?|erzähl[e]?|zeig[e]?|sag|gib|beschreibe?) (?:mir )?(?:mal )?(?:etwas |was |alles |mehr |einen überblick )?|^(?:was sagen |was steht in |was weißt du |explain |tell me (?:more |all )?|show me |what do |give me an overview of )/u,
      "",
    )
    .replace(/^(?:über |zu |about |on )?(?:die |das |den |dem |the )?/u, "");
  if (
    /^(?:(?:kardiologische[n]? |cardiology |cardiac |heart |herz ?)?(?:guidelines?|leitlinien?)(?: (?:about|on|for|über|zum|für) (?:das |the )?(?:herz|heart))?(?: say)?|herz|heart|kardiologie|cardiology|herzgesundheit|heart health)$/u.test(
      topic,
    )
  )
    return "topic";
  if (
    /^(?:gib (?:mir )?(?:mal )?(?:etwas|was+) (?:gut aus )?anschaulich(?:es)?(?: dazu)?|zeig(?:e)? (?:mir )?das (?:mal )?(?:anschaulich|grafisch)|show me (?:a visual|a diagram|that visually)|make it visual)$/u.test(
      s,
    )
  )
    return "visual";
  return null;
}

export function introduction(q, turns = []) {
  const kind = intent(q);
  if (
    !kind ||
    (kind === "visual" && turns.some((t) => t.r?.status === "answered"))
  )
    return null;
  const de = german(q, turns);
  switch (kind) {
    case "hello":
      return de
        ? "Hallo, ich bin Luna. Was möchtest du über dein Herz oder die Leitlinien wissen?"
        : "Hi, I’m Luna. What would you like to know about heart health or the guidelines?";
    case "about":
      if (/^(was kannst du|what can you do)/.test(clean(q)))
        return de
          ? "Ich kann dir zwei Empfehlungen gegenüberstellen, Fachbegriffe erklären und dir direkt die Originalseite zeigen. Such dir eine Frage aus oder sag einfach „Überrasch mich“."
          : "I can compare recommendations, explain medical terms and show you the original guideline page. Pick a question or say “Surprise me”.";

      return de
        ? "Ich bin Luna, die KI-Assistentin des Teams Scientific Data Management an der TIB. Mit CardioCite suche ich in kardiologischen Leitlinien und zeige dir, wo du die Aussagen nachlesen kannst."
        : "I’m Luna, an AI assistant from the Scientific Data Management team at TIB. I use CardioCite to look up cardiology guidelines and show you the original pages behind each answer.";
    case "smalltalk":
      return de
        ? "Danke der Nachfrage! Ich bin bereit. Was möchtest du nachschlagen?"
        : "Thanks for asking! I’m ready to help. What would you like to look up?";
    case "thanks":
      return de
        ? "Gern! Möchtest du noch etwas genauer wissen?"
        : "You’re welcome. Is there anything you’d like to explore further?";
    case "bye":
      return de ? "Bis bald!" : "Take care!";
    case "scope":
      return de
        ? "Ich bin auf Fragen zu kardiologischen Leitlinien spezialisiert. Welches Thema interessiert dich?"
        : "I can help with questions about cardiology guidelines. What would you like to explore?";
    case "visual":
      return de
        ? "Welches Thema soll ich dir anschaulich erklären?"
        : "What would you like me to illustrate?";
    case "topic":
      return de
        ? "Herzleitlinien behandeln viele verschiedene Themen. Möchtest du zum Beispiel etwas über Blutdruck, Herzrhythmus oder Bewegung erfahren? Ich kann dir die passende Stelle in einfachen Worten erklären."
        : "Heart guidelines cover a lot of ground. Are you interested in blood pressure, heart rhythm or exercise, for example? I can explain the relevant section in plain language.";
  }
}

export function topics(q, turns = []) {
  if (!["hello", "about", "topic", "visual", "scope"].includes(intent(q)))
    return [];
  return german(q, turns)
    ? [
        "Wie wird Bluthochdruck festgestellt?",
        "Was ist Vorhofflimmern?",
        "Welche Rolle spielt Bewegung nach einem Herzinfarkt?",
      ]
    : [
        "How is high blood pressure diagnosed?",
        "What is atrial fibrillation?",
        "What role does exercise play after a heart attack?",
      ];
}

export function fallback(q, turns = []) {
  return german(q, turns)
    ? "Ich kann das anhand der vorliegenden Herzleitlinien nicht sicher beantworten. Geht es um eine bestimmte Erkrankung, Untersuchung oder Behandlung? Bitte lass persönliche Angaben weg."
    : "I couldn’t verify an answer in the cardiology guidelines. Is there a particular condition, test or treatment you’d like me to look up? Please leave out personal details.";
}

export { german };

export function resolveChoice(q, turns = []) {
  const s = clean(q)
    .replace(
      /^(?:(?:ok(?:ay)?|na gut|dann|also|los|luna|bitte|please|sure|alright|well|go ahead) )+/u,
      "",
    )
    .replace(/(?: (?:mal|bitte|please|luna|doch))+$/u, "");
  const last = turns.at(-1);
  const choices = last?.r?.suggestions;
  const ordinal =
    /^(?:(?:das|die|nummer|option|the) )?(erste|zweite|dritte|first|second|third|1|2|3)(?: one| frage)?$/u.exec(
      s,
    );
  if (choices && ordinal) {
    const index = [
      "erste first 1",
      "zweite second 2",
      "dritte third 3",
    ].findIndex((group) => group.split(" ").includes(ordinal[1]));
    if (choices[index])
      return {
        lead: choices[index],
        question: choices[index],
        de: german(choices[index]),
      };
  }
  return null;
}
