import { score, explain } from "./features.js";

const $ = (id) => document.getElementById(id);
let model, reasons;

async function init() {
  try {
    const [m, r] = await Promise.all([
      fetch("model.json").then((res) => { if (!res.ok) throw new Error("no model"); return res.json(); }),
      fetch("reasons.json").then((res) => res.json()),
    ]);
    if (m.format !== "hookline-logreg-v1") throw new Error("wrong model format");
    model = m;
    reasons = r;
  } catch {
    $("status").textContent = "No trained model found. Run get_data.py and train.py, then commit docs/model.json.";
    return;
  }
  $("url").disabled = false;
  $("go").disabled = false;
  $("url").focus();
  const mt = model.metrics;
  $("model-info").textContent =
    `Model: logistic regression on 24 URL features, trained ${model.trained_at} on ` +
    `${(model.train_size + model.test_size).toLocaleString("en-US")} URLs. Test set: ` +
    `${(mt.accuracy * 100).toFixed(1)}% accuracy, ${(mt.precision * 100).toFixed(1)}% precision, ` +
    `${(mt.recall * 100).toFixed(1)}% recall.`;
  const q = new URLSearchParams(location.search).get("url");
  if (q) { $("url").value = q; check(); }
}

function verdictFor(p) {
  if (p >= 0.8) return ["Likely phishing", "bad"];
  if (p >= 0.5) return ["Suspicious", "warn"];
  return ["Looks OK", "ok"];
}

function check() {
  const url = $("url").value.trim();
  if (!url || !model) return;
  const r = score(model, url);
  const [text, cls] = verdictFor(r.probability);
  const pct = Math.round(r.probability * 100);

  $("result").hidden = false;
  $("result").className = "card " + cls;
  $("verdict").textContent = text;
  $("prob").textContent = `${pct}% phishing score`;
  $("gauge-fill").style.width = pct + "%";

  const why = explain(r.contributions, reasons, 4);
  $("reasons").replaceChildren(...(why.length ? why : ["No strong phishing signals in the URL text."])
    .map((t) => Object.assign(document.createElement("li"), { textContent: t })));

  const max = Math.max(...r.contributions.map((c) => Math.abs(c.weight)), 1e-9);
  const rows = [...r.contributions]
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .map((c) => {
      const tr = document.createElement("tr");
      const w = Math.abs(c.weight) / max * 50;
      tr.innerHTML = `<td><code></code></td><td class="num"></td><td class="bar"><span class="${c.weight > 0 ? "pos" : "neg"}" style="width:${w}%;${c.weight > 0 ? "left:50%" : `right:50%`}"></span></td>`;
      tr.querySelector("code").textContent = c.name;
      tr.querySelector(".num").textContent = Number.isInteger(c.value) ? c.value : c.value.toFixed(3);
      return tr;
    });
  document.querySelector("#features tbody").replaceChildren(...rows);
  history.replaceState(null, "", "?url=" + encodeURIComponent(url));
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); check(); });
document.querySelector(".examples").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-example]");
  if (!btn || !model) return;
  $("url").value = btn.dataset.example;
  check();
});

init();
