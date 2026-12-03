/* Letter UI for the voice pipeline.
   One ink line shows every state: black ink is the user's voice, red ink is the assistant's. */

var LANGUAGE_NAMES = {
    "en-IN": "English", "hi-IN": "Hindi", "te-IN": "Telugu", "ta-IN": "Tamil",
    "kn-IN": "Kannada", "ml-IN": "Malayalam", "mr-IN": "Marathi", "bn-IN": "Bengali",
    "gu-IN": "Gujarati", "pa-IN": "Punjabi", "od-IN": "Odia",
};

// Sarvam uses od-IN for Odia; the HTML lang tag is "or".
function htmlLang(code) {
    return code === "od-IN" ? "or" : code.split("-")[0];
}

var $ = function (id) { return document.getElementById(id); };
var el = {
    page: document.querySelector(".page"),
    welcome: $("welcome"),
    conversation: $("conversation"),
    turns: $("turns"),
    ink: $("ink"),
    status: $("status"),
    stopButton: $("stopButton"),
    retryButton: $("retryButton"),
    reconnectButton: $("reconnectButton"),
    detailsButton: $("detailsButton"),
    details: $("details"),
    chatForm: $("chatForm"),
    chatInput: $("chatInput"),
    micToggle: $("micToggle"),
    resetButton: $("resetButton"),
    devState: $("devState"),
    devHealth: $("devHealth"),
    events: $("events"),
    announcer: $("announcer"),
    welcomeTitle: $("welcomeTitle"),
};

var VIEWS = ["talk", "settings", "developer"];
var radios = Array.prototype.slice.call(document.querySelectorAll('input[name="voiceLanguage"]'));
var LANGS = radios.map(function (r) { return r.value; });

// Values from the URL hash, the server and localStorage never go into a selector unchecked.
function oneOf(value, allowed, fallback) {
    return allowed.indexOf(value) >= 0 ? value : fallback;
}

var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* ── State ── */
var socket = null;
var connected = false;
var muted = false;
var pipelineState = "idle";
var turns = [];             // {role, text, lang}
var pendingTyped = [];      // {turn, prevTiming}: typed turns waiting for the server, oldest first
var lastUserText = "";
var errorText = "";         // shown until the next turn starts
var busyTimer = null;
var reconnectDelay = 2000;
var reconnectTimer = null;
var countdownTimer = null;
var timing = null;          // {typed, start, heard, wrote, voice}
var lost = false;           // the socket dropped after it was open
var announcedKey = "";      // last status the announcer spoke

/* ── Ink line ── */
var ink = {
    ctx: el.ink.getContext("2d"),
    mode: "flat",
    level: 0,
    target: 0,
    raf: 0,
    w: 0,
    h: 0,
};

function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

var COLORS = { ink: cssVar("--ink"), muted: cssVar("--muted"), red: cssVar("--red") };

function sizeInk() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = el.ink.getBoundingClientRect();
    ink.w = rect.width;
    ink.h = rect.height;
    el.ink.width = Math.round(rect.width * dpr);
    el.ink.height = Math.round(rect.height * dpr);
    ink.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawInk(performance.now());
}

function wavePath(ctx, from, to, amp, freq, phase, seed) {
    var w = ink.w, mid = ink.h / 2;
    ctx.beginPath();
    for (var x = from; x <= to; x += 3) {
        var env = Math.pow(Math.sin(Math.PI * x / w), 0.5) * (0.6 + 0.4 * Math.sin(x * 0.007 + seed));
        var y = mid + amp * env * Math.sin(x * freq + phase) * (0.7 + 0.3 * Math.cos(x * 0.031 + phase * 0.4));
        if (x === from) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
}

function drawInk(now) {
    var ctx = ink.ctx, w = ink.w, h = ink.h, mid = h / 2;
    var still = reducedMotion.matches;
    var t = still ? 1.3 : now / 1000;
    ctx.clearRect(0, 0, w, h);
    if (!w) return;

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.setLineDash([]);

    switch (ink.mode) {
        case "speak": {
            var pulse = still ? 0.8 : 0.55 + 0.45 * Math.abs(Math.sin(t * 2.1)) * (0.7 + 0.3 * Math.sin(t * 5.3));
            ctx.strokeStyle = COLORS.red;
            ctx.lineWidth = 2.5;
            wavePath(ctx, 0, w, h * 0.42 * pulse, 0.075, t * 4, 0.8);
            ctx.stroke();
            break;
        }
        case "hear": {
            ink.level += (ink.target - ink.level) * 0.25;
            var amp = h * 0.45 * Math.max(0.08, Math.min(1, still ? 0.5 : ink.level * 2.2));
            ctx.strokeStyle = COLORS.ink;
            ctx.lineWidth = 2;
            wavePath(ctx, 0, w, amp, 0.11, t * 6, 2.1);
            ctx.stroke();
            break;
        }
        case "dots": {
            ctx.fillStyle = COLORS.red;
            for (var x = 6; x < w; x += 22) {
                ctx.globalAlpha = still ? 0.8 : 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(t * 5 - x * 0.02));
                ctx.beginPath();
                ctx.arc(x, mid, 2.2, 0, Math.PI * 2);
                ctx.fill();
            }
            ctx.globalAlpha = 1;
            break;
        }
        case "broken": {
            ctx.strokeStyle = COLORS.red;
            ctx.lineWidth = 2.5;
            wavePath(ctx, 0, w * 0.45, h * 0.3, 0.075, 0.8, 0.8);
            ctx.stroke();
            break;
        }
        case "gap":
        case "dashed":
        case "flat": {
            ctx.strokeStyle = COLORS.muted;
            ctx.lineWidth = 1.5;
            if (ink.mode === "dashed") ctx.setLineDash([4, 8]);
            ctx.beginPath();
            if (ink.mode === "gap") {
                ctx.moveTo(0, mid); ctx.lineTo(w * 0.45, mid);
                ctx.moveTo(w * 0.55, mid); ctx.lineTo(w, mid);
            } else {
                ctx.moveTo(0, mid); ctx.lineTo(w, mid);
            }
            ctx.stroke();
            break;
        }
        default:
            break; // "none": no line at all
    }
}

var ANIMATED = { speak: true, hear: true, dots: true };

// Only animate while the Talk view (and so the canvas) is on screen.
function animating() {
    return ANIMATED[ink.mode] && !reducedMotion.matches && el.page.dataset.view === "talk";
}

function loop(now) {
    drawInk(now);
    ink.raf = animating() ? requestAnimationFrame(loop) : 0;
}

function startInk() {
    if (ink.raf) cancelAnimationFrame(ink.raf);
    ink.raf = 0;
    if (animating()) ink.raf = requestAnimationFrame(loop);
    else drawInk(performance.now());
}

function setInk(mode) {
    if (ink.mode === mode) return;
    ink.mode = mode;
    startInk();
}

/* ── Screen reader announcer ── */
// Each message is a new node, so a quick "Thinking", reply, "Speaking" queue up
// instead of replacing each other before they are read.
function announce(text, lang) {
    var p = document.createElement("p");
    if (lang) p.lang = lang;
    p.textContent = text;
    el.announcer.append(p);
    while (el.announcer.children.length > 3) el.announcer.firstElementChild.remove();
}

// Speak a status only when it changes; key "" (Listening, Hearing you) stays silent.
function announceStatus(key, text) {
    if (key !== announcedKey && text) announce(text);
    announcedKey = key;
}

/* ── Status line ── */
function setStatus(text, tone, buttons) {
    el.status.textContent = text;
    if (tone) el.status.dataset.tone = tone; else delete el.status.dataset.tone;
    buttons = buttons || {};
    el.stopButton.hidden = !buttons.stop;
    el.retryButton.hidden = !buttons.retry;
    el.reconnectButton.hidden = !buttons.reconnect;
}

function render() {
    if (!connected) return; // the reconnect countdown owns the status line

    var s = pipelineState;
    if (errorText && (s === "listening" || s === "idle" || s === "error")) {
        setInk("broken");
        setStatus(errorText, "red", { retry: !!lastUserText });
        announceStatus("error:" + errorText, errorText);
        return;
    }
    if (s === "speaking") {
        setInk("speak");
        setStatus("Speaking · talk over it to interrupt", "red", { stop: true });
        announceStatus("speaking", "Speaking");
    } else if (s === "thinking" || s === "transcribing") {
        setInk("dots");
        setStatus("Thinking", "red", { stop: s === "thinking" });
        announceStatus("thinking", "Thinking");
    } else if (muted) {
        setInk("gap");
        setStatus("Mic muted · typing still works", "ink");
        announceStatus("", ""); // setMuted announces the change itself
    } else if (s === "processing_audio") {
        setInk("hear");
        setStatus("Hearing you", "ink");
        announceStatus("", "");
    } else if (s === "idle") {
        setInk("flat");
        setStatus("Starting");
        announceStatus("", "");
    } else {
        setInk("flat");
        setStatus("Listening");
        announceStatus("", "");
    }
    if (busyTimer) {
        el.status.textContent = "Still answering · send it again when I’m done";
        el.status.dataset.tone = "red";
    }
}

/* ── Conversation ── */
function nearBottom() {
    var c = el.conversation;
    return c.scrollHeight - c.scrollTop - c.clientHeight < 80;
}

function renderTurns() {
    var empty = turns.length === 0;
    el.welcome.hidden = !empty;
    el.conversation.hidden = empty;
    if (empty) {
        el.turns.textContent = "";
        return;
    }

    var stick = nearBottom();
    var lastUser = -1;
    turns.forEach(function (t, i) { if (t.role === "user") lastUser = i; });

    var frag = document.createDocumentFragment();
    turns.forEach(function (t, i) {
        var li = document.createElement("li");
        li.className = "turn turn-" + t.role;
        var text = document.createElement("span");
        if (t.lang) text.lang = htmlLang(t.lang);
        if (t.role === "user") {
            if (i !== lastUser) li.classList.add("old");
            text.textContent = "“" + t.text + "”";
            var meta = document.createElement("span");
            meta.className = "sc turn-meta";
            meta.textContent = "you · " + (t.lang ? LANGUAGE_NAMES[t.lang] : (t.typed ? "typed" : "spoken"));
            li.append(text, meta);
        } else {
            if (i === turns.length - 1) {
                li.classList.add("current");
                // Long replies step down in size so the latest one still fits on screen.
                if (t.text.length > 320) li.classList.add("long");
                else if (t.text.length > 160) li.classList.add("medium");
            }
            text.textContent = t.text;
            li.append(text);
        }
        frag.append(li);
    });
    el.turns.replaceChildren(frag);
    if (stick) el.conversation.scrollTop = el.conversation.scrollHeight;
}

function addTurn(role, text, lang, typed) {
    var turn = { role: role, text: text, lang: lang || "", typed: !!typed };
    turns.push(turn);
    if (turns.length > 40) turns.shift();
    renderTurns();
    el.conversation.scrollTop = el.conversation.scrollHeight;
    return turn;
}

/* ── Details (timings measured in the browser) ── */
function secs(ms) {
    return (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + " s";
}

function showTiming() {
    var t = timing;
    el.details.hidden = true;
    el.detailsButton.setAttribute("aria-expanded", "false");
    if (!t || !t.voice || !t.wrote || !t.start) {
        el.detailsButton.hidden = true;
        return;
    }
    // "speaking" is emitted before the voice is generated, so the clock stops at the written reply.
    var rows = [];
    if (!t.typed && t.heard) {
        rows.push(["Heard", t.heard - t.start]);
        rows.push(["Searched and wrote", t.wrote - t.heard]);
    }
    rows.push(["Reply ready", t.wrote - t.start]);
    el.details.replaceChildren();
    rows.forEach(function (r) {
        var dt = document.createElement("dt");
        dt.className = "sc";
        dt.textContent = r[0];
        var dd = document.createElement("dd");
        dd.textContent = secs(r[1]);
        el.details.append(dt, dd);
    });
    el.detailsButton.textContent = "answered in " + secs(t.wrote - t.start) + " · details";
    el.detailsButton.hidden = false;
}

/* ── Developer event log ── */
var LABELS = {
    idle: "Idle", listening: "Listening", processing_audio: "Hearing",
    transcribing: "Transcribing", thinking: "Thinking", speaking: "Speaking", error: "Error",
};

function eventDetail(state, data) {
    if (data.error) return data.error;
    if (data.info) return data.info.replace(/_/g, " ");
    if (data.text && state === "transcribing") return "heard: " + data.text;
    if (data.response) return "reply ready · " + data.response.length + " chars";
    if (data.language) return LANGUAGE_NAMES[data.language] || data.language;
    if (data.duration_ms) return Math.round(data.duration_ms) + " ms of speech";
    return "";
}

function logEvent(state, data) {
    var li = document.createElement("li");
    var time = document.createElement("time");
    time.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    var st = document.createElement("span");
    st.className = "event-state";
    st.textContent = LABELS[state] || state;
    var det = document.createElement("span");
    det.className = "event-detail";
    det.textContent = eventDetail(state, data);
    li.append(time, st, det);
    el.events.prepend(li);
    while (el.events.children.length > 60) el.events.lastElementChild.remove();
    el.devState.textContent = LABELS[pipelineState] || pipelineState;
}

/* ── Messages from the server ── */
function handle(msg) {
    var state = msg.state;
    var data = msg.data || {};
    var now = performance.now();

    if (data.audio_level !== undefined) {
        ink.target = data.audio_level;
        return;
    }
    // The hello frame on connect carries state, muted and language together.
    if (data.voice_language) {
        selectLanguage(data.voice_language);
        if (Object.keys(data).length === 1) return; // a plain set_language reply
    }
    if (typeof data.muted === "boolean") setMuted(data.muted, true);
    if (data.info === "hello" && data.voice_language === "auto") restoreSavedLanguage();

    // Echoed to every tab; an echo of the current state changes nothing.
    if (data.info === "muted" || data.info === "unmuted") {
        setMuted(data.info === "muted");
    }
    if (data.info === "busy") {
        dropRejectedTurn(data.text);
        clearTimeout(busyTimer);
        busyTimer = setTimeout(function () { busyTimer = null; render(); }, 4000);
        announce("Still answering. Send it again when I’m done.");
    }
    if (data.error && state !== "error") {
        errorText = data.error; // e.g. message too long
    }

    if (state === "error") {
        errorText = data.error || "Something went wrong.";
    } else if (state === "processing_audio" || state === "transcribing" || state === "thinking" || state === "speaking") {
        errorText = "";
    }

    if (state === "transcribing" && !data.text && data.duration_ms !== undefined) {
        timing = { typed: false, start: now };
    }
    if (state === "transcribing" && data.text) {
        lastUserText = data.text;
        if (data.source === "text_input") {
            var p = takePending(data.text);
            if (p) {
                p.turn.lang = data.language || "";
                renderTurns();
            }
        } else {
            addTurn("user", data.text, data.language);
        }
        if (timing) timing.heard = now;
    }
    if (state === "thinking" && data.response) {
        addTurn("assistant", data.response, data.language);
        announce(data.response, data.language ? htmlLang(data.language) : "");
        if (timing) timing.wrote = now;
    }
    if (state === "speaking" && timing) {
        timing.voice = now;
        showTiming();
    }
    if (data.info === "conversation_reset") {
        turns = [];
        pendingTyped = [];
        timing = null;
        errorText = "";
        showTiming();
        renderTurns();
    }

    pipelineState = state;
    logEvent(state, data);
    render();
}

/* ── WebSocket ── */
function connect() {
    clearTimeout(reconnectTimer);
    clearInterval(countdownTimer);
    var protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(protocol + "//" + window.location.host + "/ws");

    socket.addEventListener("open", function () {
        connected = true;
        reconnectDelay = 2000;
        if (lost) announce("Reconnected");
        lost = false;
        render(); // state, mute and language arrive in the server's hello frame

    });

    socket.addEventListener("message", function (event) {
        try { handle(JSON.parse(event.data)); } catch (_) {}
    });

    socket.addEventListener("close", function () {
        if (connected) {
            lost = true;
            announce("Lost the voice server. Retrying.");
        }
        connected = false;
        scheduleReconnect();
    });
}

function scheduleReconnect() {
    var left = Math.round(reconnectDelay / 1000);
    setInk("dashed");
    var tick = function () {
        setStatus("Lost the voice server · retrying in " + left + " s", "ink", { reconnect: true });
        left -= 1;
    };
    tick();
    clearInterval(countdownTimer);
    countdownTimer = setInterval(tick, 1000);
    reconnectTimer = setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 16000);
}

function send(obj) {
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    socket.send(JSON.stringify(obj));
    return true;
}

/* ── Actions ── */
// True if the question went out. lastUserText (the "Ask again" target) changes only when the
// server confirms a question, so a rejected one never becomes the retry.
function sendText(text) {
    text = text.trim();
    if (!text) return false;
    if (!send({ action: "send_text", text: text })) return false;
    errorText = "";
    pendingTyped.push({ turn: addTurn("user", text, "", true), prevTiming: timing });
    timing = { typed: true, start: performance.now() };
    showTiming();
    render();
    return true;
}

// Oldest pending typed turn, matched by text when the server says which one.
function takePending(text) {
    var i = 0;
    for (var j = 0; j < pendingTyped.length; j++) {
        if (pendingTyped[j].turn.text === text) { i = j; break; }
    }
    return pendingTyped.splice(i, 1)[0] || null;
}

// The server turned a typed message away: take it back out of the transcript.
function dropRejectedTurn(text) {
    if (!pendingTyped.length) return;
    var p = text ? takePending(text) : pendingTyped.pop(); // without text, the newest send was the one refused
    var i = turns.indexOf(p.turn);
    if (i >= 0) turns.splice(i, 1);
    timing = p.prevTiming; // the refused message never started a clock
    showTiming();
    renderTurns();
}

// quiet: apply without announcing (the hello frame on connect).
function setMuted(value, quiet) {
    var changed = value !== muted;
    muted = value;
    updateAction();
    if (changed && !quiet) announce(value ? "Mic muted" : "Mic on");
    render();
}

/* ── Composer: one button, the mic until there's a draft, then Send ── */
function hasDraft() {
    return el.chatInput.value.trim() !== "";
}

function updateAction() {
    var b = el.micToggle;
    if (hasDraft()) {
        b.dataset.mode = "send";
        b.setAttribute("aria-label", "Send");
        b.removeAttribute("aria-pressed");
        b.title = "Send (Enter)";
    } else {
        b.dataset.mode = muted ? "muted" : "mic";
        b.setAttribute("aria-label", "Mute mic");
        b.setAttribute("aria-pressed", String(muted));
        b.title = (muted ? "Unmute mic" : "Mute mic") + " (Alt+M)";
    }
}

// Browsers without CSS field-sizing grow the box here instead.
var GROWS_ITSELF = window.CSS && CSS.supports("field-sizing", "content");
function fitDraft() {
    if (GROWS_ITSELF) return;
    var t = el.chatInput;
    t.style.height = "auto";
    t.style.height = t.scrollHeight + "px"; // max-height in CSS caps it at five lines
}

function toggleMute() {
    if (send({ action: muted ? "unmute" : "mute" })) setMuted(!muted);
}

function submitDraft() {
    if (!sendText(el.chatInput.value)) return; // nothing sent: keep the draft
    el.chatInput.value = "";
    fitDraft();
    updateAction();
}

// The server forgets the reply language when it restarts; this tab remembers it.
function restoreSavedLanguage() {
    var saved = null;
    try { saved = localStorage.getItem("voiceLanguage"); } catch (_) {}
    if (saved !== "auto" && oneOf(saved, LANGS, null)) send({ action: "set_language", language: saved });
}

function selectLanguage(value) {
    var v = oneOf(value, LANGS, null);
    if (v) radios[LANGS.indexOf(v)].checked = true;
}

// Only feeds the Developer view; live state comes over the socket.
async function refreshHealth() {
    try {
        var response = await fetch("/health", { cache: "no-store" });
        var data = await response.json();
        el.devHealth.textContent = data.status === "ok" ? "healthy" : data.status;
    } catch (_) {
        el.devHealth.textContent = "health check failed";
    }
}

/* ── Views (hash routes: #talk, #settings, #developer) ── */
// moved: true on hashchange, to refresh health and move focus to the new view.
function showView(moved) {
    var name = oneOf(location.hash.slice(1), VIEWS, "talk");
    document.querySelectorAll("main[data-view]").forEach(function (m) {
        m.hidden = m.dataset.view !== name;
    });
    document.querySelectorAll("[data-view-link]").forEach(function (a) {
        if (a.dataset.viewLink === name) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
    });
    el.page.dataset.view = name;
    if (name === "talk") requestAnimationFrame(function () { sizeInk(); startInk(); });
    if (moved !== true) return;
    if (name === "developer") refreshHealth();
    if (name === "talk") {
        (el.welcome.hidden ? el.chatInput : el.welcomeTitle).focus();
    } else {
        document.querySelector('main[data-view="' + name + '"] .page-title').focus();
    }
}

/* ── Wiring ── */
el.chatForm.addEventListener("submit", function (e) {
    e.preventDefault();
    submitDraft();
});

// Enter sends; Shift+Enter starts a new line. Not while an IME is composing a word.
el.chatInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        submitDraft();
    }
});
el.chatInput.addEventListener("input", function () {
    fitDraft();
    updateAction();
});

document.querySelectorAll(".example").forEach(function (b) {
    b.addEventListener("click", function () { sendText(b.dataset.text); });
});

el.micToggle.addEventListener("click", function () {
    if (hasDraft()) submitDraft();
    else toggleMute();
});

el.stopButton.addEventListener("click", function () { send({ action: "interrupt" }); });
el.retryButton.addEventListener("click", function () { if (lastUserText) sendText(lastUserText); });
el.reconnectButton.addEventListener("click", function () {
    if (socket && socket.readyState === WebSocket.CONNECTING) return; // already trying
    reconnectDelay = 2000;
    connect();
});
el.detailsButton.addEventListener("click", function () {
    var open = el.details.hidden;
    el.details.hidden = !open;
    el.detailsButton.setAttribute("aria-expanded", String(open));
});
el.resetButton.addEventListener("click", function () { send({ action: "reset" }); });

radios.forEach(function (r) {
    r.addEventListener("change", function () {
        send({ action: "set_language", language: r.value });
        try { localStorage.setItem("voiceLanguage", r.value); } catch (_) {}
    });
});

// Keyboard: Alt+M toggles the mic (a modifier, so speech input can't trigger it);
// Escape stops a reply (not while typing).
document.addEventListener("keydown", function (e) {
    if (e.metaKey || e.ctrlKey) return;
    if (e.altKey) {
        if (e.code === "KeyM" && !e.shiftKey) {
            e.preventDefault();
            toggleMute(); // never sends, even with a draft open
        }
        return;
    }
    if (e.target.matches("input, textarea")) return;
    if (e.key === "Escape" && (pipelineState === "speaking" || pipelineState === "thinking")) send({ action: "interrupt" });
});

window.addEventListener("hashchange", function () { showView(true); });
new ResizeObserver(sizeInk).observe(el.ink);
reducedMotion.addEventListener("change", startInk);

/* ── Init ── */
selectLanguage("auto");
showView();
renderTurns();
setInk("flat");
refreshHealth();
connect();
