"""The model card's presence penalty at low temperatures ("card_penalty_min_temperature"): which sampling reaches the engine.

Strata completes a request with the card's settings.  Qwen4's card gives presence_penalty 1.5 together with temperature 0.7 (no
thinking); a request that named only temperature 0.2 got the 1.5 too, which weighs 3.5 times as much there.

    python -m unittest serve.test_card_penalty        (CPU only, no engine and no model)
    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
"""
import threading
import unittest

from serve.server import ByteTokenizer, MockEngine, Service


class Keeps(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, **kw):
        self.seen = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, **kw)


class CardPenalty(unittest.TestCase):
    def penalty(self, request, thinking=False, low=0.6, config=None, chat=None, arch="qwen4exp"):
        tok = ByteTokenizer()
        eng = Keeps(tok, "Hello.")
        svc = Service(eng, tok, None, sampling_defaults=config)
        svc.model_arch, svc.shared = arch, dict(chat or {})
        if low is not None:
            svc.card_penalty_min_temperature = low
        list(svc.run(tok.encode("Hi"), thinking, [], 16, dict(request), threading.Event()))
        return eng.seen.get("presence_penalty") or 0

    def test_a_low_temperature_gets_none(self):
        for t in (0, 0.2, 0.5, 0.59):
            self.assertEqual(self.penalty({"temperature": t}), 0, t)
        self.assertEqual(self.penalty({"temperature": 0.2, "presence_penalty": None}), 0)
        self.assertEqual(self.penalty({}, chat={"temperature": 0.3}), 0)

    def test_the_cards_own_temperature_keeps_it(self):
        for request in ({}, {"temperature": 0.7}, {"temperature": 0.6}, {"temperature": 1.0}, {"top_p": 0.9}):
            self.assertEqual(self.penalty(request), 1.5, request)

    def test_a_penalty_that_somebody_named_stays(self):
        self.assertEqual(self.penalty({"temperature": 0.2, "presence_penalty": 1.5}), 1.5)
        self.assertEqual(self.penalty({"temperature": 0.2, "presence_penalty": 0.4}), 0.4)
        self.assertEqual(self.penalty({"temperature": 0.2}, config={"presence_penalty": 1.0}), 1.0)
        self.assertEqual(self.penalty({"temperature": 0.2}, chat={"presence_penalty": 1.0}), 1.0)

    def test_thinking_has_none_anyway(self):
        self.assertEqual(self.penalty({}, thinking=True), 0)
        self.assertEqual(self.penalty({"temperature": 0.2}, thinking=True), 0)

    def test_off_and_other_families_are_as_before(self):
        self.assertEqual(self.penalty({"temperature": 0.2}, low=0), 1.5)
        self.assertEqual(self.penalty({"temperature": 0.2}, low=None), 1.5)       # a Service nobody set up: v0.2.9's
        self.assertEqual(self.penalty({"temperature": 0.2}, arch="deepseek41"), 0)


if __name__ == "__main__":
    unittest.main()
