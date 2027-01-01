"""Use the installed Strata web UI and monitor with M5N's own inference API."""

import os
import time

from serve import prometheus, server


def _gpu_indices():
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            return [int(p) for p in parts]
    return [0, 1]


class StrataWeb(server.Service):
    def __init__(self, args, engine, tokenizer, vision, lock):
        # Service checks stop markers during construction. Generation still goes
        # through M5N's tokenizer, template and streaming parser exclusively.
        class Tokenizer:
            @staticmethod
            def encode(text, parse_special=False):
                return tokenizer.ids(text, False)

        super().__init__(engine, Tokenizer(), None, args.alias, vision)
        self.fifo = lock
        self.host_names = server.host_names_for(args.host)
        self.gpu_indices = _gpu_indices()
        self.start_telemetry()

    def handler(self, api):
        ui = server.make_handler(self)
        service = self

        class Handler(ui, api):
            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/health" and not service.loaded() and not service.engine.unloaded:
                    return api.do_GET(self)  # Keep the 503 startup signal.
                if path == "/metrics" and prometheus.wants_prometheus(
                        self.headers.get("Accept", ""), self.path.partition("?")[2]):
                    return api.do_GET(self)
                if path in ("/", "/health", "/metrics", "/settings", "/config", "/mcp") or path.startswith(("/web/", "/fonts/")):
                    return ui.do_GET(self)
                return api.do_GET(self)

            def do_POST(self):
                if self.path.split("?")[0] in ("/settings", "/load", "/unload"):
                    return ui.do_POST(self)
                if not self._foreign_page():
                    return api.do_POST(self)

            def chat(self, body):
                body = service.with_shared(body, "openai")
                for key in ("temperature", "top_p", "top_k", "seed"):
                    if key in service.shared:
                        body.setdefault(key, service.shared[key])
                return api.chat(self, body)

        return Handler

    # Feed the existing Strata metrics and rate calculations. No prompts or
    # generated text are stored in the monitor.
    def begin(self, prompt, limit):
        with self.status_lock:
            self.rate.clear()
            self.status.update(busy=True, started=time.time(), first_token=None,
                               prompt_tokens=prompt, max_tokens=limit, generated=0)

    def token(self, count):
        now = time.time()
        with self.status_lock:
            if count == 1:
                self.status["first_token"] = now
            self.status["generated"] = count
            self.rate.append((now, count))

    def completed(self, finish, timings, accepted, offered):
        with self.status_lock:
            started = self.status["started"]
            row = dict(time=started, duration_s=time.time() - started, finish=finish,
                       prompt_tokens=self.status["prompt_tokens"], reused=timings["cache_n"],
                       output_tokens=timings["predicted_n"], decode_tok_s=timings["predicted_per_second"],
                       prompt_ms=timings["prompt_ms"], decode_ms=timings["predicted_ms"],
                       drafts_accepted=accepted, drafts_offered=offered)
            self.history.append(row)
            self.totals["requests"] += 1
            for key in ("prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms",
                        "drafts_accepted", "drafts_offered"):
                self.totals[key] += row[key]

    def end(self):
        with self.status_lock:
            self.status.update(busy=False)
