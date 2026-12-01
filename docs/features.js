// features.js — line-for-line port of hookline/features.py.
// Keep the two identical: tests/test_hookline.py compares their output.
// Lengths count Unicode code points ([...s].length), like Python's len().

const URL_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/([^/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$/;
const IPV4_RE = /^[0-9]{1,3}(\.[0-9]{1,3}){3}$/;

const SUSPICIOUS_WORDS = [
  "login", "log-in", "signin", "sign-in", "verify", "verification", "secure", "account",
  "update", "confirm", "password", "banking", "wallet", "unlock", "suspend", "billing",
  "invoice", "webscr", "recover", "authenticate", "support", "alert", "limited",
];
const BRANDS = [
  "paypal", "apple", "icloud", "google", "gmail", "microsoft", "office365", "outlook",
  "amazon", "netflix", "facebook", "instagram", "whatsapp", "telegram", "binance",
  "coinbase", "metamask", "steam", "dhl", "fedex", "ebay", "chase", "wellsfargo", "kaspi",
];
const SUSPICIOUS_TLDS = [
  "tk", "ml", "ga", "cf", "gq", "xyz", "top", "zip", "mov", "icu", "click", "link",
  "live", "buzz", "rest", "work", "monster", "cyou", "sbs", "cfd", "lol", "online", "site",
];
const SHORTENERS = [
  "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "ow.ly",
  "s.id", "shorturl.at", "tiny.cc", "buff.ly", "rebrand.ly",
];
const SECOND_LEVEL = ["co", "com", "net", "org", "gov", "edu", "ac"];

export const FEATURE_NAMES = [
  "url_length", "host_length", "path_length", "query_length",
  "dots_in_host", "hyphens_in_host", "subdomain_count", "host_is_ip",
  "has_at", "has_port", "uses_https", "has_punycode",
  "digit_ratio", "special_chars", "query_params", "path_depth",
  "double_slash_in_path", "suspicious_words", "brand_not_in_domain",
  "suspicious_tld", "is_shortener", "host_entropy", "longest_token", "percent_encoded",
];

const len = (s) => [...s].length;
const count = (s, sub) => s.split(sub).length - 1;

export function parse(url) {
  let text = url.trim();
  if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(text)) text = "http://" + text;
  const m = text.match(URL_RE);
  if (!m) return { scheme: "", userinfo: "", host: "", port: "", path: "", query: "", full: text };
  let [, scheme, authority, path, query] = m;
  let userinfo = "";
  const at = authority.lastIndexOf("@");
  if (at !== -1) {
    userinfo = authority.slice(0, at);
    authority = authority.slice(at + 1);
  }
  let host = authority;
  let port = "";
  const pm = authority.match(/^(.*):([0-9]+)$/);
  if (pm) [, host, port] = pm;
  return {
    scheme: scheme.toLowerCase(), userinfo, host: host.toLowerCase().replace(/\.+$/, ""),
    port, path: path || "", query: (query || "").slice(1), full: text,
  };
}

export function registeredDomain(host) {
  const labels = host.split(".").filter(Boolean);
  if (labels.length >= 3 && SECOND_LEVEL.includes(labels.at(-2)) && labels.at(-1).length === 2) {
    return labels.slice(-3).join(".");
  }
  return labels.slice(-2).join(".");
}

export function entropy(text) {
  if (!text) return 0;
  const counts = new Map();
  const chars = [...text];
  for (const ch of chars) counts.set(ch, (counts.get(ch) || 0) + 1);
  let h = 0;
  for (const c of counts.values()) h -= (c / chars.length) * Math.log2(c / chars.length);
  return h;
}

export function extract(url) {
  const p = parse(url);
  const { full, host, path, query } = p;
  const lower = full.toLowerCase();
  const isIp = IPV4_RE.test(host);
  const labels = host.split(".").filter(Boolean);
  const domain = registeredDomain(host);
  const tld = labels.length ? labels.at(-1) : "";
  const rest = domain ? lower.replace(domain, "") : lower; // String.replace(str) replaces the first match
  const tokens = lower.split(/[^a-z0-9]+/).filter(Boolean);
  const chars = [...full];

  return [
    len(full),
    len(host),
    len(path),
    len(query),
    count(host, "."),
    count(host, "-"),
    isIp ? 0 : Math.max(0, labels.length - domain.split(".").length),
    Number(isIp),
    Number(Boolean(p.userinfo) || path.includes("@")),
    Number(Boolean(p.port)),
    Number(p.scheme === "https"),
    Number(host.includes("xn--")),
    chars.filter((ch) => ch >= "0" && ch <= "9").length / Math.max(1, chars.length),
    [..."~!$*'(),;_|"].reduce((n, c) => n + count(full, c), 0),
    query.split("&").filter(Boolean).length,
    path.split("/").filter(Boolean).length,
    Number(path.includes("//")),
    SUSPICIOUS_WORDS.filter((w) => lower.includes(w)).length,
    Number(BRANDS.some((b) => rest.includes(b)) && !BRANDS.some((b) => domain.includes(b))),
    Number(SUSPICIOUS_TLDS.includes(tld)),
    Number(SHORTENERS.includes(host) || SHORTENERS.includes(domain)),
    Math.round(entropy(host) * 1e6) / 1e6,
    tokens.reduce((m, t) => Math.max(m, len(t)), 0),
    count(full, "%"),
  ];
}

// ---------- Model ----------

/** Score a URL with an exported logistic-regression model (model.json). */
export function score(model, url) {
  const raw = extract(url);
  const contributions = raw.map((x, i) => {
    const z = (transform(model, i, x) - model.mean[i]) / model.scale[i];
    return { name: FEATURE_NAMES[i], value: raw[i], z, weight: model.coef[i] * z };
  });
  const logit = model.intercept + contributions.reduce((s, c) => s + c.weight, 0);
  return { probability: 1 / (1 + Math.exp(-logit)), contributions };
}

function transform(model, i, x) {
  return model.log_features.includes(FEATURE_NAMES[i]) ? Math.log1p(x) : x;
}

/**
 * Reasons pushing toward phishing, strongest first. A reason is shown only
 * when it matches its wording: the feature is higher than usual (z > 0), or
 * for HTTPS, when it's missing.
 */
export function explain(contributions, reasons, n = 3, minWeight = 0.25) {
  return contributions
    .filter((c) => c.weight >= minWeight && (c.name === "uses_https" ? c.value === 0 : c.z > 0))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, n)
    .map((c) => reasons[c.name] || c.name);
}
