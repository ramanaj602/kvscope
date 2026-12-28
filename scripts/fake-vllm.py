#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A stand-in for `vllm serve`, to test kvscope's pod scripts without a GPU.

It speaks just enough of vLLM to run the whole kvscope chain:

- HTTP on --host/--port: GET /health, GET /metrics (prompt and prefix-cache
  hit counters), and POST /v1/completions with token-id
  prompts, streamed as server-sent events.
- KV-cache events on the --kv-events-config endpoints, in vLLM's format:
  ZMQ PUB frames [topic, 8-byte big-endian seq, MessagePack EventBatch], and
  a ROUTER replay endpoint that resends buffered batches.
- A prefix cache of FAKE_VLLM_BLOCKS 16-token blocks (default 256) with LRU
  eviction, publishing BlockStored and BlockRemoved like vLLM.

It computes nothing and its output is filler. To use it, put a `vllm` on
PATH that runs this script:

    printf '#!/bin/sh\\nexec python3 %s "$@"\\n' "$PWD/scripts/fake-vllm.py" > bin/vllm
"""

import argparse
import collections
import hashlib
import json
import queue
import signal
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import msgpack
import zmq

BLOCK = 16


class Cache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.blocks = collections.OrderedDict()  # hash -> None, oldest first
        self.lock = threading.Lock()
        # Counters for /metrics, as vLLM names them.
        self.prompt_tokens = 0
        self.hit_tokens = 0

    def prefill(self, tokens):
        """Return the KV events for one prompt's prefill."""
        events = []
        with self.lock:
            full = len(tokens) // BLOCK
            hashes, parent = [], b""
            for i in range(full):
                h = hashlib.sha256(parent + struct.pack(f"<{BLOCK}I", *tokens[i * BLOCK:(i + 1) * BLOCK])).digest()
                hashes.append(h)
                parent = h
            hit = 0
            while hit < full and hashes[hit] in self.blocks:
                self.blocks.move_to_end(hashes[hit])
                hit += 1
            new = hashes[hit:]
            self.prompt_tokens += len(tokens)
            self.hit_tokens += hit * BLOCK
            # Make room, never evicting this prompt's own blocks.
            keep = set(hashes)
            removed = []
            while len(self.blocks) + len(new) > self.capacity:
                victim = next((h for h in self.blocks if h not in keep), None)
                if victim is None:
                    break
                del self.blocks[victim]
                removed.append(victim)
            if removed:
                events.append({"type": "BlockRemoved", "block_hashes": removed,
                               "medium": "GPU", "group_idx": 0})
            if new:
                for h in new:
                    self.blocks[h] = None
                    self.blocks.move_to_end(h)
                events.append({
                    "type": "BlockStored", "block_hashes": new,
                    "parent_block_hash": hashes[hit - 1] if hit else None,
                    "token_ids": list(tokens[hit * BLOCK:full * BLOCK]),
                    "block_size": BLOCK, "lora_id": None, "medium": "GPU",
                    "group_idx": 0, "kv_cache_spec_kind": "full_attention",
                })
        return events


class Publisher(threading.Thread):
    """Owns the ZMQ sockets: publishes batches and answers replay requests."""

    def __init__(self, endpoint, replay_endpoint):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.ctx = zmq.Context()
        self.pub = self.ctx.socket(zmq.PUB)
        # As vLLM does: bind only a wildcard address; connect to any other,
        # expecting the subscriber to bind.
        if "*" in endpoint or "::" in endpoint or not endpoint.startswith("tcp://"):
            self.pub.bind(endpoint.replace("*", "0.0.0.0"))
        else:
            self.pub.connect(endpoint)
        self.router = None
        if replay_endpoint:
            self.router = self.ctx.socket(zmq.ROUTER)
            self.router.bind(replay_endpoint.replace("*", "0.0.0.0"))
        self.buffer = collections.deque(maxlen=10000)
        self.seq = 0

    def send(self, events):
        self.q.put(events)

    def run(self):
        poller = zmq.Poller()
        if self.router is not None:
            poller.register(self.router, zmq.POLLIN)
        while True:
            try:
                events = self.q.get(timeout=0.01)
                payload = msgpack.packb([time.time(), events], use_bin_type=True)
                frame = [b"", struct.pack(">Q", self.seq), payload]
                self.buffer.append((self.seq, payload))
                self.pub.send_multipart(frame)
                self.seq += 1
            except queue.Empty:
                pass
            if self.router is not None and poller.poll(0):
                ident, _, start = self.router.recv_multipart()
                start = struct.unpack(">Q", start)[0]
                for seq, payload in list(self.buffer):
                    if seq >= start:
                        self.router.send_multipart([ident, b"", b"", struct.pack(">Q", seq), payload])
                self.router.send_multipart([ident, b"", b"", struct.pack(">q", -1), b""])


def handler(cache, publisher, model):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("content-length", "0")
                self.end_headers()
            elif self.path == "/metrics":
                # The counters pod-run.sh reads, in the Prometheus text format.
                with cache.lock:
                    p, h = cache.prompt_tokens, cache.hit_tokens
                labels = f'model_name="{model}",engine="0"'
                body = (
                    f"vllm:prompt_tokens_total{{{labels}}} {p}\n"
                    f"vllm:prefix_cache_hits_total{{{labels}}} {h}\n"
                    f'vllm:prompt_tokens_cached_by_source_total{{{labels},source="device"}} {h}\n'
                    f'vllm:prompt_tokens_cached_by_source_total{{{labels},source="host"}} 0\n'
                ).encode()
                self.send_response(200)
                self.send_header("content-type", "text/plain; version=0.0.4")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            prompt = body.get("prompt")
            if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
                self.send_error(400, "this fake only takes token-id prompts")
                return
            events = cache.prefill(prompt)
            if events:
                publisher.send(events)
            n = int(body.get("max_tokens") or 1)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for i in range(n):
                chunk = {"object": "text_completion", "model": model,
                         "choices": [{"index": 0, "text": " x", "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(b"data: [DONE]\n\n")

    return H


def main():
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--kv-events-config", default="{}")
    args, _ = ap.parse_known_args()

    cfg = json.loads(args.kv_events_config)
    publisher = Publisher(cfg.get("endpoint", "tcp://127.0.0.1:5557"), cfg.get("replay_endpoint"))
    publisher.start()
    cache = Cache(int(os.environ.get("FAKE_VLLM_BLOCKS", "256")))
    server = ThreadingHTTPServer((args.host, args.port), handler(cache, publisher, args.model))
    signal.signal(signal.SIGINT, lambda *_: threading.Thread(target=server.shutdown).start())
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print("INFO [gpu_worker.py] Available KV cache memory: 0.01 GiB", file=sys.stderr, flush=True)
    tokens = int(os.environ.get("FAKE_VLLM_BLOCKS", "256")) * BLOCK
    print(f"INFO [kv_cache_utils.py] GPU KV cache size: {tokens:,} tokens", file=sys.stderr, flush=True)
    print(f"fake vllm serving {args.model} on {args.host}:{args.port}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
