// Keeps a page up to date without reloading it.
//
// /api/events says when something changed. The page is then fetched again and only the
// differences are applied, inside the elements marked data-live. Scrolling, selected text,
// open sections and whatever is typed into a form stay as they are.
"use strict";

const keyOf = (node) => (node.nodeType === Node.ELEMENT_NODE ? node.dataset.key : undefined);

/** Make `from` look like `to`, changing as few nodes as possible. */
function morph(from, to) {
  if (from.nodeType !== Node.ELEMENT_NODE) {
    if (from.nodeValue !== to.nodeValue) from.nodeValue = to.nodeValue;
    return;
  }
  for (const { name, value } of to.attributes) {
    if (from.getAttribute(name) !== value) from.setAttribute(name, value);
  }
  for (const { name } of [...from.attributes]) {
    if (!to.hasAttribute(name)) from.removeAttribute(name);
  }
  morphChildren(from, to);
}

/** Rows have a data-key, so that a row and its buttons always stay with the same job or pod. */
function morphChildren(from, to) {
  const wanted = new Set([...to.childNodes].map(keyOf));
  const keyed = new Map();
  for (const child of [...from.childNodes]) {
    const key = keyOf(child);
    if (key === undefined) continue;
    if (wanted.has(key) && !keyed.has(key)) keyed.set(key, child);
    else child.remove();
  }
  let at = from.firstChild;
  for (const next of [...to.childNodes]) {
    const key = keyOf(next);
    let match = null;
    if (key !== undefined) {
      match = keyed.get(key) ?? null;
      keyed.delete(key);
      while (match && at && at !== match && keyOf(at) === undefined) {
        const extra = at;
        at = at.nextSibling;
        extra.remove();
      }
    } else if (at && keyOf(at) === undefined && at.nodeName === next.nodeName) {
      match = at;
    }
    if (!match) {
      from.insertBefore(document.importNode(next, true), at);
      continue;
    }
    if (match === at) at = at.nextSibling;
    else from.insertBefore(match, at);
    morph(match, next);
  }
  while (at) {
    const extra = at;
    at = at.nextSibling;
    extra.remove();
  }
}

let fetching = false;
let changedMeanwhile = false;

/** Fetch this page again and apply what is different. One fetch at a time. */
async function refresh() {
  if (fetching) {
    changedMeanwhile = true;
    return;
  }
  fetching = true;
  try {
    const answer = await fetch(location.href, { cache: "no-store" });
    if (answer.ok) {
      const page = new DOMParser().parseFromString(await answer.text(), "text/html");
      for (const region of document.querySelectorAll("[data-live]")) {
        const next = page.getElementById(region.id);
        if (next) morph(region, next);
      }
    }
  } catch {
    // The daemon is away. The event stream notices, and refreshes once it is back.
  } finally {
    fetching = false;
    if (changedMeanwhile) {
      changedMeanwhile = false;
      refresh();
    }
  }
}

let events = null;
let retry = 0;

function disconnect() {
  clearTimeout(retry);
  events?.close();
  events = null;
}

function connect() {
  if (events) return;
  const offline = document.getElementById("offline");
  events = new EventSource("/api/events"); // the first event comes at once
  events.onmessage = () => {
    offline.hidden = true;
    refresh();
  };
  events.onerror = () => {
    offline.hidden = false;
    if (events?.readyState === EventSource.CLOSED) { // some browsers give up by themselves
      disconnect();
      retry = setTimeout(connect, 2000);
    }
  };
}

if (document.querySelector("[data-live]")) {
  // Hidden tabs let go: a browser opens only about six connections to one server, and each
  // stream takes one of them.
  const follow = () => (document.hidden ? disconnect() : connect());
  document.addEventListener("visibilitychange", follow);
  window.addEventListener("pageshow", follow);
  window.addEventListener("pagehide", disconnect);
}
