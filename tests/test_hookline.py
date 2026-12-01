"""Run from the repo root:  python -m unittest discover tests"""

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hookline import data, model  # noqa: E402
from hookline.explain import explain  # noqa: E402
from hookline.features import FEATURE_NAMES, extract, parse, registered_domain  # noqa: E402
import synthetic  # noqa: E402

PARITY_URLS = [
    "https://www.google.com/",
    "google.com",
    "http://192.168.0.1/admin/login.php",
    "https://paypal.com.secure-login-3921.xyz/verify?id=12&token=abc",
    "http://user:pass@evil.tk:8080/path//redirect",
    "https://bit.ly/3xYz",
    "https://xn--pple-43d.com/",
    "https://news.bbc.co.uk/sport/football?x=1#top",
    "HTTPS://Example.COM./A%20B",
    "ftp://files.example.org/a/b/c.txt",
    "https://пример.рф/путь?ключ=значение",
    "https://emoji-👋.example.com/😀😀",
    "",
    "://broken",
    "http://a.b.c.d.e.f.example.com/~user/(x)!;,*$'|_",
]


def feature(url, name):
    return extract(url)[FEATURE_NAMES.index(name)]


class FeatureTests(unittest.TestCase):
    def test_parse(self):
        p = parse("HTTPS://user@Shop.Example.COM:8443/a/b?x=1&y=2#frag")
        self.assertEqual((p["scheme"], p["userinfo"], p["host"], p["port"], p["path"], p["query"]),
                         ("https", "user", "shop.example.com", "8443", "/a/b", "x=1&y=2"))
        self.assertEqual(parse("example.com/path")["host"], "example.com")

    def test_registered_domain(self):
        self.assertEqual(registered_domain("a.b.example.com"), "example.com")
        self.assertEqual(registered_domain("news.bbc.co.uk"), "bbc.co.uk")
        self.assertEqual(registered_domain("shop.kaspi.com.kz"), "kaspi.com.kz")

    def test_signals(self):
        self.assertEqual(feature("http://10.0.0.1/x", "host_is_ip"), 1)
        self.assertEqual(feature("http://10.0.0.1/x", "subdomain_count"), 0)
        self.assertEqual(feature("http://a@b.com", "has_at"), 1)
        self.assertEqual(feature("http://b.com:81", "has_port"), 1)
        self.assertEqual(feature("https://b.com", "uses_https"), 1)
        self.assertEqual(feature("https://xn--80ak6aa92e.com", "has_punycode"), 1)
        self.assertEqual(feature("https://bit.ly/abc", "is_shortener"), 1)
        self.assertEqual(feature("https://x.y.z.example.com", "subdomain_count"), 3)
        self.assertEqual(feature("http://e.com/a//b", "double_slash_in_path"), 1)
        self.assertEqual(feature("http://e.com/login/verify", "suspicious_words"), 2)
        self.assertEqual(feature("http://e.xyz", "suspicious_tld"), 1)

    def test_brand_only_flags_impostors(self):
        self.assertEqual(feature("https://www.paypal.com/signin", "brand_not_in_domain"), 0)
        self.assertEqual(feature("https://paypal.com.secure-login.xyz/", "brand_not_in_domain"), 1)
        self.assertEqual(feature("https://evil.com/apple/id", "brand_not_in_domain"), 1)

    def test_never_crashes(self):
        for u in PARITY_URLS:
            self.assertEqual(len(extract(u)), len(FEATURE_NAMES))


class DataTests(unittest.TestCase):
    def write_csv(self, rows, header):
        fh = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8")
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_phiusiil_preset_and_dedupe(self):
        path = self.write_csv([["https://www.google.com", "1"], ["http://bad.xyz/login", "0"],
                               ["http://bad.xyz/login", "0"]], ["URL", "label"])
        urls, labels = data.load_csv(path, **{"url_col": "URL", "label_col": "label", "phish": "0"})
        self.assertEqual(urls, ["https://www.google.com", "http://bad.xyz/login"])
        self.assertEqual(labels, [0, 1])
        self.assertEqual(data.sanity_check(urls, labels), [])

    def test_inverted_labels_detected(self):
        problems = data.sanity_check(["https://www.google.com", "http://bad.xyz"], [1, 0])
        self.assertTrue(any("inverted" in p for p in problems))

    def test_one_class_and_missing_column(self):
        self.assertTrue(data.sanity_check(["a", "b"], [0, 0]))
        path = self.write_csv([["x", "1"]], ["link", "label"])
        with self.assertRaises(ValueError):
            data.load_csv(path)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        urls, labels = synthetic.make()
        cls.model, cls.metrics = model.train(urls, labels)
        cls.tmp = tempfile.mkdtemp()
        cls.path = Path(cls.tmp) / "model.json"
        model.save(cls.model, cls.path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_pipeline_learns_synthetic_signal(self):
        self.assertGreater(self.metrics["results"][0]["roc_auc"], 0.9)
        self.assertEqual(len(self.model["coef"]), len(FEATURE_NAMES))

    def test_save_load_and_score(self):
        m = model.load(self.path)
        bad = model.score(m, "http://paypal-verify-123.xyz/login.php?id=5")["probability"]
        good = model.score(m, "https://www.github.com/about")["probability"]
        self.assertGreater(bad, good)

    def test_explain_matches_wording(self):
        r = model.score(self.model, "http://paypal-verify-123.xyz/login.php?id=5")
        reasons = explain(r["contributions"], n=5)
        self.assertTrue(reasons)
        r2 = model.score(self.model, "https://www.github.com/about")
        self.assertNotIn("Not using HTTPS", explain(r2["contributions"], n=24, min_weight=-99))

    def test_load_rejects_wrong_format(self):
        bad = Path(self.tmp) / "bad.json"
        bad.write_text(json.dumps({"format": "x"}))
        with self.assertRaises(ValueError):
            model.load(bad)

    def test_cli(self):
        from hookline.__main__ import main
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--model", str(self.path), "http://paypal-verify-123.xyz/login.php", "https://github.com"])
        self.assertEqual(code, 1)
        self.assertIn("paypal-verify", out.getvalue())
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--model", str(Path(self.tmp) / "none.json"), "x"]), 2)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_python_and_browser_agree(self):
        """Features and scores from docs/features.js must match Python exactly."""
        script = (
            "import('./docs/features.js').then(f => {"
            "const m = JSON.parse(require('fs').readFileSync(process.argv[1], 'utf8'));"
            "const urls = JSON.parse(process.argv[2]);"
            "console.log(JSON.stringify(urls.map(u => ({x: f.extract(u), p: f.score(m, u).probability}))));"
            "});"
        )
        res = subprocess.run(["node", "-e", script, str(self.path), json.dumps(PARITY_URLS)],
                             cwd=ROOT, capture_output=True, text=True, check=True)
        js = json.loads(res.stdout)
        for url, got in zip(PARITY_URLS, js):
            py = extract(url)
            for name, a, b in zip(FEATURE_NAMES, py, got["x"]):
                self.assertAlmostEqual(a, b, places=5, msg=f"{name} differs for {url!r}")
            self.assertAlmostEqual(model.score(self.model, url)["probability"], got["p"], places=6, msg=url)


if __name__ == "__main__":
    unittest.main()
