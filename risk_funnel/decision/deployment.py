import hashlib
import http.client
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from torch import nn
from torch.ao.quantization import default_dynamic_qconfig, float_qparams_weight_only_qconfig, quantize_dynamic

from ..corpus import LABELS, normalize
from ..expert import cpu_setup
from ..io import read_json, write_json
from .data import OPTIONS, ROUTES, SENDERS, VERSION, State
from .evaluation import option_names, policy_probabilities, probabilities
from .model import Codec


def quant_backend():
    engines = torch.backends.quantized.supported_engines
    for engine in ("x86", "fbgemm", "qnnpack"):
        if engine in engines:
            torch.backends.quantized.engine = engine
            return engine
    raise ValueError(f"No supported CPU INT8 backend among {engines}")


def export(model, codec, checkpoint, cfg, temps, validation_states, directory):
    directory.mkdir()
    fp32 = model.merged()
    engine = quant_backend()
    int8 = quantize_dynamic(fp32, {nn.Linear: default_dynamic_qconfig,
                                   "encoder.embeddings.word_embeddings": float_qparams_weight_only_qconfig})
    example = codec.encode(validation_states[:2])
    # Check both an unseen shape and a different batch size after disk round-trip.
    probes = [codec.encode(validation_states[2:3]), codec.encode(validation_states[3:8])]
    artifacts, loaded = {}, {}
    for name, net in (("fp32", fp32), ("int8", int8)):
        with torch.inference_mode():
            traced = torch.jit.freeze(torch.jit.trace(net.eval(), example, check_trace=False).eval())
            path = directory / f"{name}.pt"
            torch.jit.save(traced, str(path))
            disk = torch.jit.load(str(path), map_location="cpu").eval()
            for batch in probes:
                torch.testing.assert_close(disk(*batch), net(*batch), rtol=1e-4, atol=1e-4)
                if name == "fp32":
                    torch.testing.assert_close(disk(*batch), model(*batch), rtol=1e-3, atol=2e-4)
        if name == "int8" and "quantized::linear_dynamic" not in str(disk.inlined_graph):
            raise RuntimeError("Exported graph has no quantized linear operator")
        artifacts[name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        loaded[name] = disk
    shutil.copyfile(checkpoint / "vocab.txt", directory / "vocab.txt")
    manifest = dict(policy_version=VERSION, criteria=dict(OPTIONS), engine=engine, text_tokens=cfg["text_tokens"],
                    cpu_threads=cfg["cpu_threads"], temperatures=temps, artifacts=artifacts)
    if codec.risk_only:
        manifest["risk_only"] = True
    write_json(directory / "manifest.json", manifest)
    return manifest, loaded


class Runtime:
    def __init__(self, directory, precision):
        manifest = read_json(directory / "manifest.json")
        if manifest["policy_version"] != VERSION or manifest["criteria"] != dict(OPTIONS):
            raise ValueError("Exported policy does not match this runtime")
        cpu_setup(manifest["cpu_threads"])
        if precision == "int8":
            if manifest["engine"] not in torch.backends.quantized.supported_engines:
                raise ValueError("This INT8 export requires its original CPU backend")
            torch.backends.quantized.engine = manifest["engine"]
        path = directory / f"{precision}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["artifacts"][precision]["sha256"]:
            raise ValueError("Model fingerprint mismatch")
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        self.codec = Codec(directory / "vocab.txt", manifest["text_tokens"], risk_only=manifest.get("risk_only", False))
        self.temps = manifest["temperatures"]

    @torch.inference_mode()
    def decide(self, item):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or item.get("sender") not in SENDERS:
            raise ValueError("Expected text and sender (unknown, saved, blocked)")
        text = normalize(item["text"])
        if not text or len(item["text"]) > 10000:
            raise ValueError("SMS must contain 1 to 10000 characters")
        names = item.get("options", option_names())
        if (not isinstance(names, list) or len(names) != 2 or any(not isinstance(x, list) for x in names)
                or sorted(names[0]) != sorted(LABELS) or sorted(names[1]) != sorted(ROUTES)):
            raise ValueError("Options must permute the two fixed candidate sets")
        choices = LABELS + ROUTES
        order = tuple(tuple(choices.index(name) for name in group) for group in names)
        inputs = self.codec.encode([State("", text, item["sender"])], order[:1] if self.codec.risk_only else order)
        scores = self.model(*inputs).numpy()
        if self.codec.risk_only:
            risk = softmax(scores.astype(float) / self.temps[0], axis=1)
            p = policy_probabilities(risk, [item["sender"]])[0]
        else:
            p = probabilities(scores, self.temps)[0]
        return dict(risk=dict(zip(LABELS, map(float, p[:2]))), route=dict(zip(ROUTES, map(float, p[2:]))),
                    risk_label=LABELS[int(p[:2].argmax())], route_label=ROUTES[int(p[2:].argmax())],
                    policy_version=VERSION)


def server(runtime, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/decide":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                body = runtime.decide(json.loads(self.rfile.read(length)))
                status = 200
            except (ValueError, TypeError) as exc:
                body, status = {"error": str(exc)}, 400
            content = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass
    return HTTPServer(("127.0.0.1", port), Handler)


def latency_stats(times):
    return dict(requests=len(times), p50_ms=float(np.percentile(times, 50)),
                p95_ms=float(np.percentile(times, 95)), p99_ms=float(np.percentile(times, 99)))


def loadtest(directory, cases, requests, clients, precision, replicas=1):
    if requests < 1 or not 1 <= clients <= 32 or not 1 <= replicas <= 4:
        raise ValueError("Positive request count, 1–32 clients and 1–4 replicas required")
    ports = []
    with ExitStack() as stack:
        for _ in range(replicas):
            httpd = stack.enter_context(server(Runtime(directory, precision), 0))
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(httpd.shutdown)
            ports.append(httpd.server_port)

        def call(i):
            row = cases[i % len(cases)]
            packet = json.dumps({"text": row["text"], "sender": row["sender"]}).encode()
            started = perf_counter()
            conn = http.client.HTTPConnection("127.0.0.1", ports[i % replicas], timeout=30)
            try:
                conn.request("POST", "/decide", packet, {"Content-Type": "application/json"})
                response = conn.getresponse()
                result = json.loads(response.read())
                if (response.status != 200 or result.get("policy_version") != VERSION or
                        any(set(result.get(key,{})) != set(options) or
                            not np.isclose(sum(result[key].values()), 1., atol=1e-6, rtol=0)
                            for key,options in (("risk", LABELS), ("route", ROUTES)))):
                    raise RuntimeError("Local HTTP benchmark request failed")
            finally:
                conn.close()
            return (perf_counter() - started) * 1000

        for i in range(min(10, requests)):
            call(i)
        with ThreadPoolExecutor(max_workers=clients) as pool:
            start = perf_counter()
            times = list(pool.map(call, range(requests)))
            elapsed = perf_counter() - start
    return dict(**latency_stats(times), precision=precision, clients=clients, replicas=replicas,
                throughput_rps=requests/elapsed, wall_seconds=elapsed, elapsed_ms=times,
                boundary="loopback HTTP, client round robin, one serial worker per model copy, new connection per SMS")
