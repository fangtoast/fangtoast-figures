"""在仓库外运行，验证输出与数据检查。"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def render(self, *args, success=True):
        p = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ROOT / "scripts/render.py", *args],
            cwd=self.work,
            capture_output=True,
            encoding="utf8",
        )
        if not success:
            self.assertNotEqual(p.returncode, 0)
            return p.stderr
        self.assertEqual(p.returncode, 0, p.stderr)
        return self.work / "fangtoast-output"

    def test_templates(self):
        out = self.render("all", "--english")
        manifests = list(out.glob("*/manifest.json"))
        self.assertEqual(len(manifests), 18)
        for f in manifests:
            meta = json.loads(f.read_text(encoding="utf8"))
            self.assertEqual(len(meta["files"]), 3)
            for name, digest in meta["files"].items():
                path = f.parent / name
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                if path.suffix == ".svg":
                    self.assertTrue(ET.parse(path).findall(".//{*}text"))
                elif path.suffix == ".pdf":
                    self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
                elif path.suffix == ".png":
                    self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))

        # Each series has four bars and one matching legend swatch.
        svg = (out / "bar/bar.svg").read_text(encoding="utf8").lower()
        for fill, edge in [
            ("a6cbe8", "88a6be"),
            ("a8dfc2", "8ab79f"),
            ("f39c93", "c78079"),
        ]:
            self.assertEqual(
                svg.count(f"fill: #{fill}; stroke: #{edge}; stroke-width: 1.15"), 5
            )

    def test_diagram(self):
        out = self.render("diagram", "--spec", ROOT / "assets/branches.json")
        svg = ET.parse(out / "diagram/diagram.svg")
        self.assertIsNotNone(svg.find(".//*[@id='node-fusion']"))
        self.assertIsNotNone(svg.find(".//*[@id='label-fusion']"))

    def test_custom_csv(self):
        csv = self.work / "input.csv"
        args = [
            "line",
            "--csv",
            csv,
            "--config",
            ROOT / "assets/config.json",
            "--kind",
            "synthetic",
            "--source",
            "CI test",
        ]
        csv.write_text(
            "series,x,mean,lower,upper\nA,0,2,1,3\nA,1,4,3,5\n", encoding="utf8"
        )
        out = self.render(*args)
        meta = json.loads((out / "line/manifest.json").read_text(encoding="utf8"))
        self.assertEqual(meta["source"], "CI test")
        self.assertEqual(
            meta["data_sha256"], hashlib.sha256(csv.read_bytes()).hexdigest()
        )
        csv.write_text(
            "series,x,mean,lower,upper\nA,0,2,1,3\nA,1,4,5,3\n", encoding="utf8"
        )
        self.assertIn("lower <= mean <= upper", self.render(*args, success=False))


if __name__ == "__main__":
    unittest.main()
