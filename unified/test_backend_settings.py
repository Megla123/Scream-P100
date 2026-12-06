from contextlib import redirect_stderr
from io import StringIO
import unittest

from backend_settings import prepare_launch
from config import DEFAULTS, occurrences, resolve


class BackendSettingsTest(unittest.TestCase):
    def prepare(self, **values):
        effective, _ = resolve({"settings": {"backend": "q4e", **values}}, {}, {})
        return prepare_launch(effective, DEFAULTS, occurrences)

    def test_unsupported_values_warn_and_are_not_forwarded(self):
        log = StringIO()
        with redirect_stderr(log):
            settings, ignored = self.prepare(engine_options={"parallel": 5, "batch": 4},
                                             env={"ink2_sampling": "1", "q4e_slot_ctx": "8192"})
        self.assertEqual(settings["engine_options"], {"--batch": 4})
        self.assertEqual(settings["env"], {"Q4E_SLOT_CTX": "8192"})
        self.assertEqual(ignored, {"INK2_SAMPLING"})
        self.assertIn("q4e (serve) does not use engine_options.parallel", log.getvalue())
        self.assertIn("q4e (serve) does not use env.ink2_sampling", log.getvalue())

    def test_invalid_backend_value_fails_before_launch(self):
        for options in ({"batch": 17}, {"batch": True}, {"batch": [1, 2]}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, r"batch must be an integer from 1 to 16"):
                self.prepare(engine_options=options)
        with self.assertRaisesRegex(ValueError, r"context must be an integer from 16"):
            self.prepare(context=15)

    def test_native_mode_does_not_forward_serve_parameters(self):
        with redirect_stderr(StringIO()) as log:
            settings, _ = self.prepare(mode="native", engine_options={"batch": 8, "greedy": 20}, port=1234)
        self.assertEqual(settings["engine_options"], {"--greedy": 20})
        self.assertIn("does not use port", log.getvalue())
        self.assertIn("does not use engine_options.batch", log.getvalue())
