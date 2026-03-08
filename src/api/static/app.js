const ICONS = {
    idle: "○",
    listening: "◉",
    processing_audio: "≈",
    transcribing: "✦",
    thinking: "◆",
    speaking: "◌",
    error: "!",
};

const LABELS = {
    idle: "Idle",
    listening: "Listening",
    processing_audio: "Processing Audio",
    transcribing: "Transcribing",
    thinking: "Reasoning",
    speaking: "Speaking",
    error: "Error",
};

const DETAILS = {
    idle: "Waiting for live voice input from the host machine.",
    listening: "Microphone stream is open and the detector is waiting for speech.",
    processing_audio: "Speech was detected and the segment is being prepared.",
    transcribing: "Audio is being converted into text.",
    thinking: "The assistant is generating a response with available context.",
    speaking: "Speech synthesis is active and playback is in progress.",
    error: "The pipeline reported an error state.",
};

/* ── DOM References ── */
const el = {
    connectionPill: document.getElementById("connectionPill"),
    connLabel: document.getElementById("connLabel"),
    heroState: document.getElementById("heroState"),
    healthValue: document.getElementById("healthValue"),
    statusCard: document.getElementById("statusCard"),
    statusIcon: document.getElementById("statusIcon"),
    statusLabel: document.getElementById("statusLabel"),
    statusDetail: document.getElementById("statusDetail"),
    chatFeed: document.getElementById("chatFeed"),
    emptyState: document.getElementById("emptyState"),
    timeline: document.getElementById("timeline"),
    resetButton: document.getElementById("resetButton"),
    micToggle: document.getElementById("micToggle"),
    micRing: document.getElementById("micRing"),
    micSvg: document.getElementById("micSvg"),
    micSvgMuted: document.getElementById("micSvgMuted"),
    micStatusLabel: document.getElementById("micStatusLabel"),
    micHint: document.getElementById("micHint"),
    levelBar: document.getElementById("levelBar"),
    chatForm: document.getElementById("chatForm"),
    chatInput: document.getElementById("chatInput"),
    typingIndicator: document.getElementById("typingIndicator"),
    typingText: document.getElementById("typingText"),
    interruptBtn: document.getElementById("interruptBtn"),
    interruptLabel: document.getElementById("interruptLabel"),
};

let socket = null;
let isMuted = false;
let currentState = "idle";
let isSpeaking = false;

/* ── Connection status ── */
function setConnection(connected) {
    el.connectionPill.classList.toggle("connected", connected);
    el.connectionPill.classList.toggle("disconnected", !connected);
    el.connLabel.textContent = connected ? "Connected" : "Disconnected";
}

/* ── State management ── */
function updateState(state, data) {
    currentState = state;
    el.statusCard.dataset.state = state;
    el.statusIcon.textContent = ICONS[state] || "?";
    el.statusLabel.textContent = LABELS[state] || state;
    el.heroState.textContent = LABELS[state] || state;
    el.statusDetail.textContent = deriveDetail(state, data);

    // Track speaking/thinking for interrupt button
    var wasActive = isSpeaking;
    isSpeaking = (state === "speaking" || (state === "thinking" && !data.response));
    if (isSpeaking !== wasActive) {
        updateInterruptUI();
    }

    // Show/hide typing indicator
    if (state === "thinking" && !data.response) {
        showTyping("Thinking");
    } else if (state === "transcribing" && !data.text) {
        showTyping("Transcribing");
    } else {
        hideTyping();
    }
}

function deriveDetail(state, data) {
    if (state === "transcribing" && data.text) {
        return "Captured text: " + data.text;
    }
    if (state === "thinking" && data.response) {
        return "Response generated and ready for playback.";
    }
    if (state === "listening" && data.info === "barge_in") {
        return "Barge-in detected. Playback was interrupted for a new user turn.";
    }
    if (state === "idle" && data.info === "conversation_reset") {
        return "Conversation history cleared. Waiting for a new turn.";
    }
    return DETAILS[state] || "State updated.";
}

/* ── Typing indicator ── */
function showTyping(label) {
    el.typingIndicator.style.display = "flex";
    el.typingText.textContent = label;
}

function hideTyping() {
    el.typingIndicator.style.display = "none";
}

/* ── Chat feed helpers ── */
function clearEmptyState() {
    if (el.emptyState) {
        el.emptyState.remove();
        el.emptyState = null;
    }
}

function formatTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function addMessage(role, text) {
    if (!text) return;
    clearEmptyState();

    var card = document.createElement("article");
    card.className = "message message-" + role;

    var header = document.createElement("div");
    header.className = "message-header";

    var label = document.createElement("span");
    label.className = "message-label";
    label.textContent = role === "user" ? "You" : "Assistant";

    var time = document.createElement("span");
    time.className = "message-time";
    time.textContent = formatTime();

    header.append(label, time);

    var body = document.createElement("p");
    body.className = "message-text";
    body.textContent = text;

    card.append(header, body);
    el.chatFeed.appendChild(card);
    el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
}

function resetChat() {
    el.chatFeed.innerHTML = "";
    var empty = document.createElement("div");
    empty.className = "empty-state";
    empty.id = "emptyState";
    empty.innerHTML =
        '<div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" width="42" height="42"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg></div>' +
        "<p>No messages yet</p>" +
        "<span>Speak into the microphone or type below to start a conversation.</span>";
    el.chatFeed.appendChild(empty);
    el.emptyState = empty;
}

/* ── Interrupt controls ── */
function updateInterruptUI() {
    el.interruptBtn.style.display = isSpeaking ? "flex" : "none";
}

function interruptResponse() {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify({ action: "interrupt" }));
    isSpeaking = false;
    updateInterruptUI();
}

/* ── Mic controls ── */
function setMicUI(muted) {
    isMuted = muted;
    el.micSvg.style.display = muted ? "none" : "block";
    el.micSvgMuted.style.display = muted ? "block" : "none";
    el.micRing.classList.toggle("muted", muted);
    el.micRing.classList.toggle("active", !muted);
    el.micStatusLabel.textContent = muted ? "Muted" : "Active";
    el.micHint.textContent = muted
        ? "Microphone is muted. Click the button to unmute."
        : "Server mic is streaming. Click the button to mute.";

    if (muted) {
        el.levelBar.style.width = "0%";
    }
}

function toggleMic() {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    var action = isMuted ? "unmute" : "mute";
    socket.send(JSON.stringify({ action: action }));
    setMicUI(!isMuted);
}

/* ── Audio level meter ── */
function updateLevel(level) {
    if (isMuted) return;
    var pct = Math.min(Math.max(level * 100, 0), 100);
    el.levelBar.style.width = pct + "%";
}

/* ── Timeline ── */
function addTimelineItem(state, data) {
    var item = document.createElement("article");
    item.className = "timeline-item";
    item.dataset.state = state;

    var marker = document.createElement("div");
    marker.className = "timeline-marker";

    var card = document.createElement("div");
    card.className = "timeline-card";

    var head = document.createElement("div");
    head.className = "timeline-head";

    var stateLabel = document.createElement("span");
    stateLabel.className = "timeline-state";
    stateLabel.textContent = LABELS[state] || state;

    var timestamp = document.createElement("span");
    timestamp.className = "timeline-time";
    timestamp.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

    var detail = document.createElement("p");
    detail.className = "timeline-detail";
    detail.textContent = deriveDetail(state, data);

    head.append(stateLabel, timestamp);
    card.append(head, detail);
    item.append(marker, card);

    el.timeline.prepend(item);

    while (el.timeline.children.length > 8) {
        el.timeline.lastElementChild.remove();
    }
}

/* ── Health check ── */
async function refreshHealth() {
    try {
        var response = await fetch("/health", { cache: "no-store" });
        var data = await response.json();
        el.healthValue.textContent = data.status === "ok" ? "Healthy" : data.status;

        if (data.pipeline_state) {
            updateState(data.pipeline_state, {});
        }

        if (typeof data.muted === "boolean") {
            setMicUI(data.muted);
        }
    } catch (_) {
        el.healthValue.textContent = "Unavailable";
    }
}

/* ── WebSocket ── */
function connect() {
    var protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(protocol + "//" + window.location.host + "/ws");

    socket.addEventListener("open", function () {
        setConnection(true);
        setMicUI(isMuted);
    });

    socket.addEventListener("close", function () {
        setConnection(false);
        setTimeout(connect, 2000);
    });

    socket.addEventListener("message", function (event) {
        var msg = JSON.parse(event.data);
        var state = msg.state;
        var data = msg.data || {};

        // Audio level updates
        if (data.audio_level !== undefined) {
            updateLevel(data.audio_level);
        }

        // Mute/unmute confirmations
        if (data.info === "muted") {
            setMicUI(true);
        } else if (data.info === "unmuted") {
            setMicUI(false);
        }

        updateState(state, data);
        addTimelineItem(state, data);

        // Chat messages
        if (state === "transcribing" && data.text && data.source !== "text_input") {
            addMessage("user", data.text);
        }

        if (state === "thinking" && data.response) {
            addMessage("assistant", data.response);
        }

        // Conversation reset
        if (state === "idle" && data.info === "conversation_reset") {
            resetChat();
        }
    });
}

/* ── Text input (chat composer) ── */
function sendText(text) {
    if (!text || !socket || socket.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify({ action: "send_text", text: text }));
    addMessage("user", text);
}

/* ── Event listeners ── */
el.micToggle.addEventListener("click", toggleMic);
el.interruptBtn.addEventListener("click", interruptResponse);

el.resetButton.addEventListener("click", function () {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ action: "reset" }));
    }
});

el.chatForm.addEventListener("submit", function (e) {
    e.preventDefault();
    var text = el.chatInput.value.trim();
    if (text) {
        sendText(text);
        el.chatInput.value = "";
    }
});

/* ── Init ── */
setMicUI(false);
refreshHealth();
connect();