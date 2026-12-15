(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const chatEl = $("chat");
  const emptyEl = $("empty");
  const form = $("composer");
  const input = $("input");
  const sendBtn = $("send");
  const counter = $("counter");
  const boot = $("boot");
  const bootTitle = $("boot-title");
  const bootMsg = $("boot-msg");
  const bootBar = $("boot-bar");
  const bootPct = $("boot-pct");
  const bootNote = $("boot-note");
  const dot = $("status-dot");
  const topStatus = $("top-status");
  const statParams = $("stat-params");
  const statCopy = $("stat-copy");
  const statCompose = $("stat-compose");
  const mobileMeta = $("mobile-meta");

  let ready = false;
  let pending = false;

  const formatInt = (value) => new Intl.NumberFormat("fr-FR").format(value);
  const formatPct = (value) => `${Math.round(value * 100)} %`;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function normalise(text) {
    return text
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .toUpperCase()
      .replace(/[^A-Z ]+/g, " ")
      .replace(/ +/g, " ")
      .trim();
  }

  function scrollDown() {
    chatEl.scrollTo({ top: chatEl.scrollHeight, behavior: "smooth" });
  }

  function setStatus(text, state) {
    topStatus.textContent = text;
    topStatus.classList.toggle("ready", state === "ready");
    dot.classList.toggle("ready", state === "ready");
    dot.classList.toggle("error", state === "error");
  }

  function renderStatus(status) {
    const model = status.model || {};
    const copy = model.copy || {};
    const compose = model.compose || {};
    if (model.total_params) {
      statParams.textContent = formatInt(model.total_params);
      mobileMeta.textContent = `${formatInt(model.total_params)} param.`;
    }
    if (typeof copy.score === "number") {
      statCopy.textContent = formatPct(copy.score);
      statCopy.title = `${copy.score_label || "exactitude"} · ${copy.steps} pas · ${formatInt(copy.params)} paramètres`;
    }
    if (typeof compose.score === "number") {
      statCompose.textContent = formatPct(compose.score);
      statCompose.title = `${compose.score_label || "exactitude"} · ${compose.steps} pas · ${formatInt(compose.params)} paramètres`;
    }

    if (status.ready) {
      setStatus("en ligne · CPU", "ready");
      boot.hidden = true;
      if (!ready) {
        ready = true;
        input.disabled = false;
        sendBtn.disabled = false;
        input.focus();
      }
      return;
    }

    if (status.phase === "error") {
      setStatus("hors service", "error");
      boot.hidden = false;
      bootTitle.textContent = "Le modèle n'a pas pu démarrer";
      bootMsg.textContent = status.error || status.message || "Erreur inconnue.";
      bootBar.style.width = "100%";
      bootBar.style.background = "linear-gradient(90deg, #fb7185, #f59e0b)";
      bootPct.textContent = "erreur";
      bootNote.textContent =
        "Vérifiez que les dépendances sont installées puis relancez : " +
        "OMP_NUM_THREADS=1 .venv/bin/python -m chat.server --port 3000";
      return;
    }

    setStatus("se réveille…", "loading");
    boot.hidden = false;
    const progress = Math.max(0, Math.min(1, status.progress || 0));
    bootBar.style.width = `${Math.round(progress * 100)}%`;
    bootPct.textContent = `${Math.round(progress * 100)} %`;
    bootMsg.textContent = status.message || "Préparation du modèle…";
    bootTitle.textContent =
      status.phase === "copy" || status.phase === "compose"
        ? "Entraînement en cours"
        : "Réveil du modèle";
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      const status = await response.json();
      renderStatus(status);
      if (!status.ready) {
        window.setTimeout(pollStatus, status.phase === "error" ? 2500 : 700);
      }
    } catch (error) {
      boot.hidden = false;
      setStatus("hors ligne", "error");
      bootTitle.textContent = "Serveur introuvable";
      bootMsg.textContent = "Impossible de joindre le serveur local.";
      bootBar.style.width = "0%";
      bootPct.textContent = "—";
      bootNote.textContent =
        "Lancez : OMP_NUM_THREADS=1 .venv/bin/python -m chat.server --port 3000";
      window.setTimeout(pollStatus, 2000);
    }
  }

  function addUserMessage(text) {
    const row = el("article", "msg user");
    const bubble = el("div", "bubble");
    bubble.append(el("p", "text", text));
    row.append(bubble);
    chatEl.append(row);
    scrollDown();
  }

  function buildTrace(trace) {
    const wrap = el("div", "trace");
    const line = el("div", "trace-line");
    line.append(document.createTextNode("entrée "));
    const value = el("b", null, `« ${trace.input || "—"} »`);
    line.append(value);
    if (Array.isArray(trace.rules) && trace.rules.length) {
      line.append(document.createTextNode(` · règles ${trace.rules.join(" → ")}`));
    }
    wrap.append(line);

    const tokens = Array.isArray(trace.tokens) ? trace.tokens : [];
    if (tokens.length) {
      const grid = el("div", "trace-grid");
      for (const token of tokens) {
        const cell = el("div", "trace-cell");
        const char = el("span", "trace-char", token.char === " " ? "␣" : token.char);
        const bar = el("span", "trace-bar");
        const fill = document.createElement("i");
        fill.style.width = `${Math.max(3, Math.round((token.p || 0) * 100))}%`;
        bar.append(fill);
        cell.append(char, bar);
        grid.append(cell);
      }
      wrap.append(grid);
      wrap.append(
        el(
          "div",
          "trace-line",
          `${tokens.length} pas de génération · probabilité du symbole choisi, case par case`
        )
      );
    }
    wrap.hidden = true;
    return wrap;
  }

  function addAssistantMessage(data) {
    const row = el("article", "msg assistant");
    const avatar = el("div", "avatar small");
    avatar.append(el("span"));
    const bubble = el("div", "bubble");
    const isLetter = data.skill === "chaine" && data.reply.length === 1;
    const text = el("p", "text" + (isLetter ? " letter" : ""), data.reply);
    bubble.append(text);

    if (data.truncated) {
      bubble.append(
        el("p", "note", "Texte coupé à 16 lettres : c'est la taille sur laquelle le modèle est entraîné.")
      );
    }
    if (data.warning) bubble.append(el("p", "note", data.warning));

    const meta = el("div", "meta");
    const chip = el("span", `chip ${data.skill || "interface"}`);
    chip.textContent = data.label || data.skill || "modèle";
    meta.append(chip);

    if (data.detail) meta.append(el("span", "meta-item", data.detail));
    if (typeof data.confidence === "number") {
      const item = el("span", "meta-item", `p. ${formatPct(data.confidence)}`);
      item.title = "Probabilité moyenne que le modèle donne aux symboles qu'il a choisis.";
      meta.append(item);
    }
    if (data.latency_ms) {
      meta.append(el("span", "meta-item", `${data.latency_ms.toFixed(1)} ms`));
    }

    if (data.trace && Array.isArray(data.trace.tokens) && data.trace.tokens.length) {
      const toggle = el("button", "trace-toggle", "voir la trace");
      toggle.type = "button";
      toggle.setAttribute("aria-expanded", "false");
      const trace = buildTrace(data.trace);
      toggle.addEventListener("click", () => {
        trace.hidden = !trace.hidden;
        toggle.textContent = trace.hidden ? "voir la trace" : "masquer la trace";
        toggle.setAttribute("aria-expanded", String(!trace.hidden));
        if (!trace.hidden) scrollDown();
      });
      meta.append(toggle);
      bubble.append(meta, trace);
    } else {
      bubble.append(meta);
    }

    row.append(avatar, bubble);
    chatEl.append(row);
    scrollDown();
  }

  function addSystemMessage(text) {
    const row = el("article", "msg assistant error");
    const avatar = el("div", "avatar small");
    avatar.append(el("span"));
    const bubble = el("div", "bubble");
    bubble.append(el("p", "text", text));
    row.append(avatar, bubble);
    chatEl.append(row);
    scrollDown();
  }

  function showTyping() {
    const row = el("article", "msg assistant typing");
    row.id = "typing";
    const avatar = el("div", "avatar small");
    avatar.append(el("span"));
    const bubble = el("div", "bubble");
    const dots = el("div", "typing-dots");
    dots.append(el("span"), el("span"), el("span"));
    bubble.append(dots);
    row.append(avatar, bubble);
    chatEl.append(row);
    scrollDown();
  }

  function removeTyping() {
    const typing = $("typing");
    if (typing) typing.remove();
  }

  function updateCounter() {
    const useful = normalise(input.value).length;
    counter.textContent = useful > 16 ? "16+" : String(useful);
    counter.classList.toggle("over", useful > 16);
  }

  function autoGrow() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
  }

  async function send(message) {
    const text = (message !== undefined ? message : input.value).trim();
    if (!ready || pending || !text) return;
    if (emptyEl) emptyEl.remove();

    pending = true;
    sendBtn.disabled = true;
    addUserMessage(text);
    input.value = "";
    updateCounter();
    autoGrow();
    showTyping();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      const data = await response.json();
      removeTyping();
      if (response.status === 503) {
        addSystemMessage("P.U.L.S.E. termine son réveil. Réessayez dans un instant.");
        renderStatus(data);
      } else if (!response.ok) {
        addSystemMessage(data.message || "Le modèle n'a pas pu répondre.");
      } else {
        addAssistantMessage(data);
      }
    } catch (error) {
      removeTyping();
      addSystemMessage("Connexion perdue. Vérifiez que le serveur tourne toujours.");
    } finally {
      pending = false;
      sendBtn.disabled = !ready;
      input.disabled = !ready;
      input.focus();
      updateCounter();
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send();
    }
  });

  input.addEventListener("input", () => {
    updateCounter();
    autoGrow();
  });

  $("help-btn").addEventListener("click", () => send("Aide"));

  document.querySelectorAll("[data-send]").forEach((button) => {
    button.addEventListener("click", () => send(button.dataset.send));
  });

  updateCounter();
  pollStatus();
})();
