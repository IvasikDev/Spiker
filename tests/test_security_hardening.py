import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SecurityHardeningStaticTests(unittest.TestCase):
    def test_application_logs_are_rotated_and_bounded(self):
        source = (ROOT / "scripts" / "app_logging.py").read_text(encoding="utf-8")
        self.assertIn("RotatingFileHandler", source)
        self.assertIn("LOG_MAX_BYTES = 5 * 1024 * 1024", source)
        self.assertIn("LOG_BACKUP_COUNT = 3", source)

    def test_builtin_ai_does_not_put_secret_on_command_line(self):
        source = (ROOT / "scripts" / "local_ai.py").read_text(encoding="utf-8")
        self.assertNotIn("--api-key", source)
        self.assertNotIn("token_urlsafe", source)
        self.assertIn("stdout=subprocess.PIPE", source)
        self.assertIn("RotatingFileHandler", source)

    def test_lan_http_disclosure_requires_ui_confirmation(self):
        source = (ROOT / "scripts" / "UI" / "AI_page.py").read_text(encoding="utf-8")
        self.assertIn("незашифрованный HTTP", source)
        self.assertIn("StandardButton.No", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
