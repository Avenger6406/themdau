// ThêmDấu demo page. Sends the typed text to /api/restore and draws the answer: letters the model
// changed in red, close calls as buttons that open the other readings. No framework, no build step.
"use strict";

// A choice the model is less sure of than this gets underlined. The model card can override it.
let unsureBelow = 0.85;

const input = document.getElementById("input");
const output = document.getElementById("output");
const statusLine = document.getElementById("status");
const copyButton = document.getElementById("copy");
const popover = document.getElementById("popover");
const teencodeBox = document.getElementById("teencode");

let pieces = []; // the last answer, edited in place when the reader picks another reading
let controller = null;
let timer = null;

function letters(original, restored) {
  // The restored word has the same length as the typed one: only marks differ.
  const fragment = document.createDocumentFragment();
  const typed = Array.from(original);
  Array.from(restored).forEach((ch, i) => {
    if (ch !== typed[i]) {
      const mark = document.createElement("span");
      mark.className = "mark";
      mark.textContent = ch;
      fragment.append(mark);
    } else {
      fragment.append(ch);
    }
  });
  return fragment;
}

function render() {
  closePopover();
  output.replaceChildren();
  let unsure = 0;
  pieces.forEach((piece, index) => {
    if (!piece.is_word) {
      output.append(piece.restored);
      return;
    }
    // A rewritten piece of teencode is all new, so all red; otherwise only the letters that changed.
    const content = piece.teencode
      ? Object.assign(document.createElement("span"), { className: "mark", textContent: piece.restored })
      : letters(piece.original, piece.restored);
    const isUnsure = piece.confidence !== null && piece.confidence < unsureBelow && piece.alternatives.length > 1;
    if (isUnsure || piece.teencode) {
      unsure += isUnsure ? 1 : 0;
      const button = document.createElement("button");
      button.type = "button";
      button.className = isUnsure ? "choice unsure" : "choice";
      button.dataset.index = String(index);
      button.setAttribute("aria-haspopup", "dialog");
      button.setAttribute("aria-expanded", "false");
      const doubt = isUnsure ? `, chắc ${Math.round(piece.confidence * 100)}%` : "";
      const typed = piece.teencode ? `, viết lại từ “${piece.original}”` : "";
      button.setAttribute("aria-label", `${piece.restored}${typed}${doubt}. Xem lựa chọn`);
      button.append(content);
      output.append(button);
    } else {
      output.append(content);
    }
  });
  output.classList.remove("updated");
  void output.offsetWidth; // restart the short settle animation
  output.classList.add("updated");
  copyButton.disabled = pieces.length === 0;
  return unsure;
}

function describe(words, unsure, rewritten, milliseconds) {
  if (words === 0) return "";
  const parts = [`${words} từ, ${milliseconds.toFixed(0)} ms.`];
  if (rewritten > 0) parts.push(`${rewritten} chữ gõ tắt đã viết lại.`);
  parts.push(unsure === 0 ? "Không có chỗ nào phân vân." : `${unsure} chỗ phân vân.`);
  return parts.join(" ");
}

async function restore() {
  const text = input.value;
  if (!text.trim()) {
    pieces = [];
    output.replaceChildren(Object.assign(document.createElement("span"), { className: "placeholder", textContent: "Kết quả hiện ở đây khi bạn gõ." }));
    statusLine.textContent = "";
    copyButton.disabled = true;
    return;
  }
  controller?.abort();
  controller = new AbortController();
  try {
    const response = await fetch("/api/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, teencode: teencodeBox.checked }),
      signal: controller.signal,
    });
    if (response.status === 429) {
      statusLine.textContent = "Bạn gửi hơi nhiều trong một phút. Đợi chút rồi thử lại.";
      return;
    }
    if (!response.ok) throw new Error(String(response.status));
    const answer = await response.json();
    pieces = answer.pieces;
    const unsure = render();
    const words = pieces.filter((p) => p.is_word);
    statusLine.textContent = describe(words.length, unsure, words.filter((p) => p.teencode).length, answer.milliseconds);
  } catch (error) {
    if (error.name === "AbortError") return;
    statusLine.textContent = "Không kết nối được máy chủ. Kiểm tra mạng rồi gõ lại.";
  }
}

function schedule() {
  clearTimeout(timer);
  timer = setTimeout(restore, 220);
}

function closePopover() {
  if (popover.hidden) return;
  popover.hidden = true;
  popover.replaceChildren();
  output.querySelector('[aria-expanded="true"]')?.setAttribute("aria-expanded", "false");
}

function openPopover(button) {
  const index = Number(button.dataset.index);
  const piece = pieces[index];
  popover.replaceChildren();
  if (piece.teencode) {
    const note = document.createElement("p");
    note.className = "popover-note";
    note.textContent = `Bạn gõ “${piece.original}”`;
    popover.append(note);
  }
  piece.alternatives.forEach(([form, share]) => {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "option";
    const word = document.createElement("span");
    word.textContent = form;
    const meter = document.createElement("span");
    meter.className = "meter";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(2, share * 100)}%`;
    meter.append(fill);
    const label = document.createElement("span");
    label.className = "share";
    label.textContent = `${Math.round(share * 100)}%`;
    option.append(word, meter, label);
    option.addEventListener("click", () => {
      pieces[index] = { ...piece, restored: form, confidence: 1 };
      render();
      statusLine.textContent = `Đã đổi thành “${form}”.`;
      input.focus();
    });
    popover.append(option);
  });
  if (piece.teencode) {
    const keep = document.createElement("button");
    keep.type = "button";
    keep.className = "option keep";
    keep.textContent = `Giữ nguyên “${piece.original}”`;
    keep.addEventListener("click", () => {
      pieces[index] = { ...piece, restored: piece.original, teencode: false, confidence: null, alternatives: [] };
      render();
      statusLine.textContent = `Đã giữ nguyên “${piece.original}”.`;
      input.focus();
    });
    popover.append(keep);
  }
  const box = button.getBoundingClientRect();
  popover.style.left = `${Math.min(window.scrollX + box.left, window.scrollX + document.documentElement.clientWidth - 230)}px`;
  popover.hidden = false;
  // Below the word, unless that runs off the screen and there is room above.
  const height = popover.offsetHeight;
  const above = box.bottom + 8 + height > window.innerHeight && box.top - 8 - height > 0;
  popover.style.top = `${window.scrollY + (above ? box.top - 8 - height : box.bottom + 8)}px`;
  button.setAttribute("aria-expanded", "true");
  popover.querySelector("button")?.focus();
}

input.addEventListener("input", schedule);
// Remember the teencode switch between visits (storage can be unavailable; then it is simply on).
try {
  teencodeBox.checked = localStorage.getItem("themdau.teencode") !== "off";
} catch {}
teencodeBox.addEventListener("change", () => {
  try {
    localStorage.setItem("themdau.teencode", teencodeBox.checked ? "on" : "off");
  } catch {}
  restore();
});
output.addEventListener("click", (event) => {
  const button = event.target.closest(".choice");
  if (!button) return;
  const wasOpen = button.getAttribute("aria-expanded") === "true";
  closePopover();
  if (!wasOpen) openPopover(button);
});
document.addEventListener("click", (event) => {
  if (!popover.hidden && !popover.contains(event.target) && !event.target.closest(".choice")) closePopover();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closePopover();
});
document.querySelectorAll("[data-example]").forEach((chip) => {
  chip.addEventListener("click", () => {
    input.value = chip.dataset.example;
    input.focus();
    restore();
  });
});
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(pieces.map((p) => p.restored).join(""));
    statusLine.textContent = "Đã chép vào bộ nhớ tạm.";
  } catch {
    statusLine.textContent = "Trình duyệt không cho chép. Bôi đen kết quả rồi chép tay nhé.";
  }
});

// Fill the results table from the metrics that ship with the model.
fetch("/api/model")
  .then((response) => (response.ok ? response.json() : null))
  .then((model) => {
    if (!model) return;
    if (typeof model.unsure_below === "number") {
      unsureBelow = model.unsure_below;
      if (pieces.length) render();
    }
    const percent = (value) => `${(value * 100).toFixed(1).replace(".", ",")}%`;
    document.querySelectorAll("[data-metric]").forEach((cell) => {
      const [test, method, metric] = cell.dataset.metric.split(":");
      const value = model.metrics?.[test]?.[method]?.[metric];
      if (typeof value === "number") cell.textContent = percent(value);
    });
    document.querySelectorAll("[data-teencode]").forEach((cell) => {
      const value = model.teencode?.[cell.dataset.teencode];
      if (typeof value === "number") cell.textContent = Number.isInteger(value) ? String(value) : percent(value);
    });
    const size = document.querySelector("[data-size]");
    if (size && typeof model.int8_megabytes === "number") {
      size.textContent = `${model.int8_megabytes.toFixed(1).replace(".", ",")} MB`;
    }
  })
  .catch(() => {});
