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
            settings, ignored = self.prepare(engine_options={"parallel": 5, "concurrent_requests": 4},
                                             env={"ink2_sampling": "1", "q4e_slot_ctx": "8192"})
        self.assertEqual(settings["engine_options"], {"--concurrent-requests": 4})
        self.assertEqual(settings["env"], {"Q4E_SLOT_CTX": "8192"})
        self.assertEqual(ignored, {"INK2_SAMPLING"})
        self.assertIn("q4e (serve) does not use engine_options.parallel", log.getvalue())
        self.assertIn("q4e (serve) does not use env.ink2_sampling", log.getvalue())

    def test_invalid_backend_value_fails_before_launch(self):
        for options in ({"concurrent_requests": 17}, {"concurrent_requests": True}, {"concurrent_requests": [1, 2]}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, r"concurrent_requests must be an integer from 1 to 16"):
                self.prepare(engine_options=options)
        with self.assertRaisesRegex(ValueError, r"context must be an integer from 16"):
            self.prepare(context=15)

    def test_native_mode_does_not_forward_serve_parameters(self):
        with redirect_stderr(StringIO()) as log:
            settings, _ = self.prepare(mode="native", engine_options={"concurrent_requests": 8, "max_new_tokens": 20}, port=1234)
        self.assertEqual(settings["engine_options"], {"--max-new-tokens": 20})
        self.assertIn("does not use port", log.getvalue())
        self.assertIn("does not use engine_options.concurrent_requests", log.getvalue())

    def test_q4e_prefill_modes_are_validated_and_scoped_to_q4e(self):
        for name, last_valid in (("q4e_pf_hcsplit", 2), ("q4e_pf_tskip", 1),
                                 ("q4e_pf_gdnside", 2), ("q4e_selr", 2)):
            with self.subTest(setting=name):
                settings, _ = self.prepare(env={name: last_valid})
                self.assertEqual(settings["env"], {name.upper(): last_valid})
                with self.assertRaisesRegex(ValueError, rf"env\.{name} must be an integer"):
                    self.prepare(env={name: last_valid + 1})
                with redirect_stderr(StringIO()) as log:
                    settings, ignored = self.prepare(backend="strata-split", env={name: last_valid})
                self.assertEqual(settings["env"], {})
                self.assertEqual(ignored, {name.upper()})
                self.assertIn(f"strata-split (serve) does not use env.{name}", log.getvalue())

    def test_image_switch_and_inkling_vision_pack_use_different_values(self):
        for backend in ("q4e", "strata", "strata-split"):
            with self.subTest(backend=backend):
                active, _ = self.prepare(backend=backend, engine_options={"vision": True})
                self.assertTrue(active["engine_options"]["--vision"])
                with self.assertRaisesRegex(ValueError, r"engine_options.vision must be true or false"):
                    self.prepare(backend=backend, engine_options={"vision": "vision.pack"})
        active, _ = self.prepare(backend="strata-inkling", engine_options={"vision_pack": "/data/vision.pack"})
        self.assertEqual(active["engine_options"]["--vision-pack"], "/data/vision.pack")
        with self.assertRaisesRegex(ValueError, r"engine_options.vision_pack must be nonempty text"):
            self.prepare(backend="strata-inkling", engine_options={"vision_pack": True})
