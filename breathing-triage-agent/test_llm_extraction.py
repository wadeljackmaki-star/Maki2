"""
Tests for the LLM (Ollama) part WITHOUT needing Ollama installed.
A tiny fake Ollama server runs on this computer and sends back a fixed reply,
so we can check the request, the validation, the merging and the fallback.

Run:  python test_llm_extraction.py
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import triage_agent
from coordinator_agent import Coordinator
from triage_agent import ask_from, merge_facts, hybrid_extract, QUESTIONS

# What the fake LLM will "say". Includes a made-up fact and a bad value to check they're rejected.
FAKE_LLM_ANSWER = {fact: "not_mentioned" for fact in QUESTIONS}
FAKE_LLM_ANSWER.update({
    "breathless": "yes",
    "known_asthma": "yes",
    "cannot_finish_sentences": "yes",
    "fever": "no",
    "made_up_fact": "yes",          # not in the knowledge base -> must be ignored
    "chest_pain": "maybe",          # not a valid answer -> must be ignored
})
received = {}


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):                                   # /api/tags
        self.reply({"models": [{"name": "fake-model:1b"}]})

    def do_POST(self):                                  # /api/chat
        received.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.reply({"message": {"role": "assistant", "content": json.dumps(FAKE_LLM_ANSWER)}})


def check(name, condition):
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    return condition


def main():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    triage_agent.OLLAMA_URL = f"http://127.0.0.1:{server.server_port}"

    results = []
    facts = triage_agent.llm_extract("I have asthma, I'm so short of breath I can't finish sentences")
    results.append(check("LLM facts read correctly", facts == {
        "breathless": True, "known_asthma": True, "cannot_finish_sentences": True, "fever": False}))
    results.append(check("made-up fact and invalid answer rejected",
                         "made_up_fact" not in facts and "chest_pain" not in facts))
    results.append(check("request used first installed model", received.get("model") == "fake-model:1b"))
    results.append(check("request used JSON schema + temperature 0",
                         "properties" in received.get("format", {})
                         and received.get("options", {}).get("temperature") == 0))

    merged = merge_facts({"fever": True, "chest_pain": True}, {"fever": True, "chest_pain": False, "fever_x": 1})
    results.append(check("merge: agreement kept, disagreement left unknown",
                         merged.get("fever") is True and "chest_pain" not in merged))

    level, advice, explanation = Coordinator(ask_from({})).run("asthma, can't finish sentences")
    results.append(check("full coordinator run with LLM -> EMERGENCY", level == "EMERGENCY"))

    server.shutdown()
    triage_agent.OLLAMA_URL = "http://127.0.0.1:9"       # nothing listening here
    facts, method = hybrid_extract("I have asthma and I'm short of breath")
    results.append(check("falls back to keywords when Ollama is down",
                         method.startswith("keywords only") and facts.get("known_asthma") is True))

    print(f"\n{sum(results)}/{len(results)} LLM tests passed")


if __name__ == "__main__":
    main()
