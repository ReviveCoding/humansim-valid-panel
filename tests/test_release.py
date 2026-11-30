"""Release entry points and the aggregate ANES results shown to readers."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ReleaseChecks(unittest.TestCase):
    def test_help_and_unknown_command_do_not_create_study_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "checkout"
            (checkout / "tools").mkdir(parents=True)
            launcher = checkout / "tools/g8.sh"
            shutil.copyfile(ROOT / "tools/g8.sh", launcher)
            env = dict(os.environ, G8_PYTHON="/missing/interpreter")
            for option, status in [("--help", 0), ("unknown-command", 2)]:
                with self.subTest(option=option):
                    result = subprocess.run(["bash", str(launcher), option], cwd=tmp, env=env,
                                            text=True, capture_output=True, check=False)
                    self.assertEqual(result.returncode, status)
                    self.assertIn("verify", result.stdout if status == 0 else result.stderr)
                    self.assertEqual(list(checkout.iterdir()), [checkout / "tools"])

    def test_readme_reports_the_paired_aggregate_results(self):
        result = json.loads((ROOT / "results/anes-contact.json").read_text())
        text = (ROOT / "README.md").read_text().replace("−", "-")
        scores = result["weighted_brier"]
        rows = dict(re.findall(r"^\| ([^|]+?) \| (0\.\d+) \|$", text, flags=re.MULTILINE))
        for key, code in [("F0_E4", "E4, F0"), ("E6", "E6"), ("F1", "F1"), ("F3", "F3")]:
            matches = [v for label, v in rows.items() if label.endswith(f"({code})")]
            self.assertEqual(matches, [f"{scores[key]:.8f}"])
        for reference, key in [("F0", "F0_E4"), ("F1", "F1")]:
            contrast = result["paired_delta_brier"][f"F3_minus_{reference}"]
            delta = contrast["point"]
            lower, upper = contrast["ci95"]
            self.assertTrue(math.isclose(delta, scores["F3"] - scores[key], abs_tol=1e-12))
            self.assertLessEqual(lower, delta)
            self.assertLessEqual(delta, upper)
            self.assertRegex(text, rf"F3 minus {reference} (?:Brier )?difference was "
                                   + re.escape(f"{delta:+.8f}") + r" \((?:95% interval )?"
                                   + re.escape(f"{lower:+.8f} to {upper:+.8f}") + r"\)")
        counts = result["counts"]
        self.assertEqual(counts["early"] + counts["late"], counts["scored"])
        for key in ("issued", "scored", "early", "late", "yes"):
            self.assertIn(f"{counts[key]:,}", text)
        self.assertIn(f'{sum(result["psu_deletions"].values()):,} paired PSU deletions', text)


if __name__ == "__main__":
    unittest.main()
