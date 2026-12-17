import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
// Import the exact browser module without changing the project's CJS defaults.
const source = await readFile(new URL("../chat/conversation.js", import.meta.url));
const { introduction, topics, fallback, resolveChoice } = await import("data:text/javascript;base64," + source.toString("base64"));

for (const text of ["hey", "Hey Luna! 👋", "Hi!", "hello", "Moin!", "Guten Morgen", "Hallo Luna"]) {
  assert.match(introduction(text), /Luna/, text);
}
assert.match(introduction("Who are you?"), /Scientific Data Management/);
assert.match(introduction("Wer bist du?"), /CardioCite/);
assert.match(introduction("Danke!"), /Gern/);
assert.match(introduction("Tell me a joke"), /cardiology/);
for (const text of ["Erkläre mir die guidelines über das herz", "Erklär mir die Herzleitlinien", "Leitlinien zum Herz", "Herz", "Bitte erkläre mir das Herz", "Tell me about the heart", "Explain the cardiology guidelines", "What do the guidelines say?"]) {
  assert.ok(introduction(text),text);
  assert.equal(topics(text).length,3);
  for (const suggestion of topics(text)) assert.equal(introduction(suggestion), null);
}
const previous = [{ q:"Wie wird Vorhofflimmern erkannt?", r:{status:"answered"} }];
for (const text of ["Hi, what is atrial fibrillation?", "Hey Luna, was ist Herzschwäche?", "What is a Class I recommendation?", "Explain heart failure", "Ist mein hoher Blutdruck gefährlich?", "Was ist eine Leitlinie?", "Leitlinien bei akutem Koronarsyndrom", "Herzrasen", "Wie geht es dir nach einem Herzinfarkt?", "Und bei Kindern?", "Zeig mir das grafisch", "exercise in hot weather", "gib mal wass gut aus anschaulich dazu"]) {
  assert.equal(introduction(text, previous),null,text);
}
assert.match(fallback("Und bei Kindern?"), /vorliegenden/);
assert.match(fallback("What about children?"), /verify/);
assert.equal(topics("Thanks").length,0);
console.log("Conversation routing and topic hand-off passed");
const suggestions=topics("Was kannst du?");
const offered=[{q:"Was kannst du?",r:{status:"introduction",suggestions}}];
assert.equal(resolveChoice("Okay beeindrucke mich mal",offered),null);
assert.equal(resolveChoice("das zweite",offered).question,suggestions[1]);
assert.equal(resolveChoice("Luna, surprise me!"),null);
assert.equal(resolveChoice("das zweite bei Brustschmerzen",offered),null);
