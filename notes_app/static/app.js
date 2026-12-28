const form = document.getElementById("form");
const $ = (id) => document.getElementById(id);
let currentId = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;  // never innerHTML: document text is untrusted
  if (className) node.className = className;
  return node;
}

function setBusy(busy) {
  $("loading").hidden = !busy;
  form.querySelectorAll("button").forEach((b) => (b.disabled = busy));
}

async function post(url, body) {
  setBusy(true);
  $("error").hidden = true;
  try {
    const response = await fetch(url, {
      method: "POST", body,
      headers: { "X-CSRF-Token": form.elements.csrf_token.value },
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Request failed. Reload the page and try again.");
    return data;
  } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
    return null;
  } finally {
    setBusy(false);
  }
}

function showSource(data) {
  $("source").textContent = data.text;
  $("words").textContent = `(${data.words} words)`;
}

function clearResult() {
  currentId = null;
  $("actions").hidden = true;
  $("summary").replaceChildren(el("p", "No summary yet."));
  ["points", "terms", "warnings"].forEach((id) => $(id).replaceChildren());
}

$("preview").addEventListener("click", async () => {
  const data = await post("/api/preview", new FormData(form));
  if (data) { clearResult(); showSource(data); }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = new FormData(form);
  clearResult();
  const data = await post("/api/summarize", body);
  if (!data) return;
  currentId = data.id;
  showSource(data);
  const result = data.result;
  $("summary").replaceChildren();
  result.sections.forEach((section) => {
    $("summary").append(el("h3", section.heading));
    if (result.style === "paragraph") {
      $("summary").append(el("p", section.bullets.join(" ")));
    } else {
      const list = document.createElement("ul");
      list.append(...section.bullets.map((b) => el("li", b)));
      $("summary").append(list);
    }
  });
  $("points").replaceChildren(...result.key_points.map((p) => el("li", p)));
  $("terms").replaceChildren(...result.key_terms.flatMap((t) => [el("span", t, "term"), " "]));
  $("warnings").replaceChildren(...result.warnings.map((w) => el("p", w, "alert")));
  $("save").textContent = "Save to my summaries";
  document.querySelectorAll("[data-fmt]").forEach((a) => {
    a.href = `/documents/${currentId}/export/${a.dataset.fmt}`;
  });
  $("actions").hidden = false;
});

$("save").addEventListener("click", async () => {
  if (await post(`/api/documents/${currentId}/save`)) $("save").textContent = "Saved ✓";
});
