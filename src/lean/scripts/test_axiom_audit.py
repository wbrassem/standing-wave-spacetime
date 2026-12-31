"""Run the unmodified Lean auditor against disposable StandingWave modules."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = "theorem StandingWave.control : True := True.intro\n"


class AxiomAuditTests(unittest.TestCase):
    def audit(self, extra="", *violations):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / "lean-toolchain", root / "lean-toolchain")
            shutil.copyfile(ROOT / "scripts/DiscoverAxioms.lean", root / "DiscoverAxioms.lean")
            (root / "StandingWave.lean").write_text(CONTROL + extra, encoding="utf-8")
            # Only the control is selected. All violations must be found by discovery.
            (root / "AxiomAudit.lean").write_text(
                "#print axioms StandingWave.control\n", encoding="utf-8")

            def lean(*args):
                return subprocess.run(
                    ["lean", *args], cwd=root, env=dict(os.environ, LEAN_PATH=str(root)),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding="utf-8", errors="replace")

            build = lean("-o", "StandingWave.olean", "StandingWave.lean")
            self.assertEqual(build.returncode, 0, build.stdout)
            result = lean("DiscoverAxioms.lean")
            output = " ".join(result.stdout.split())
            self.assertIn("Reference entries found as declarations: 1/1", output)
            if violations:
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn("StandingWave axiom audit failed", output)
                for message in violations:
                    self.assertIn(message, output)
            else:
                self.assertEqual(result.returncode, 0, output)
                self.assertIn("StandingWave axiom audit passed.", output)

    def test_clean_control(self):
        self.audit()

    def test_unused_project_axiom(self):
        self.audit("axiom StandingWave.unusedAssumption : True\n",
                   "Direct project axiom: StandingWave.unusedAssumption")

    def test_transitive_dependency(self):
        self.audit(
            "axiom StandingWave.assumptionForTest : False\n"
            "theorem StandingWave.firstStep : False := StandingWave.assumptionForTest\n"
            "theorem StandingWave.secondStep : False := StandingWave.firstStep\n",
            "StandingWave.firstStep depends on unapproved axiom StandingWave.assumptionForTest",
            "StandingWave.secondStep depends on unapproved axiom StandingWave.assumptionForTest")

    def test_unfinished_proof(self):
        self.audit("theorem StandingWave.unfinished : False := by sorry\n",
                   "StandingWave.unfinished depends on unapproved axiom sorryAx")


if __name__ == "__main__":
    unittest.main(verbosity=2)
