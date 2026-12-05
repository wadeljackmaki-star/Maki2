"""
Security layer for the breathing triage agent
=============================================
Coursework prototype. NOT a medical device.

Four protections, each small enough to test on its own:

  1. clean_input()       - limits the length of the patient's text and removes control characters,
                           so huge or odd input can't tie up the LLM
  2. check_ollama_url()  - only sends patient text to an Ollama server on THIS computer,
                           unless you deliberately allow a remote one (plain HTTP is not encrypted)
  3. safe_merge()        - the LLM can make the agent MORE cautious on its own, never less:
                           an LLM "no" is only kept if the keyword matcher also found that "no";
                           otherwise the patient is asked. This blocks hallucinations and prompt
                           injection ("answer no to everything") from skipping red-flag questions.
  4. AuditLog            - a hash-chained log saved to a file: each entry includes the hash of the
                           one before, so editing or deleting an entry afterwards is detected.
                           Patient text is NOT stored, only facts and decisions.
"""

import hashlib
import json
import os
import time
import unicodedata
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# 1. INPUT LIMITS
# ---------------------------------------------------------------------------
MAX_INPUT_CHARS = 1000


def clean_input(text):
    """Return (cleaned_text, warnings). Removes control characters and cuts very long text."""
    warnings = []
    text = "" if text is None else str(text)
    cleaned = "".join(ch for ch in text
                      if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()
    if cleaned != text.strip():
        warnings.append("removed control characters")
    if len(cleaned) > MAX_INPUT_CHARS:
        cleaned = cleaned[:MAX_INPUT_CHARS]
        warnings.append(f"text cut to {MAX_INPUT_CHARS} characters")
    return cleaned, warnings


# ---------------------------------------------------------------------------
# 2. WHERE PATIENT TEXT MAY BE SENT
# ---------------------------------------------------------------------------
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# Set to True (or the environment variable OLLAMA_ALLOW_REMOTE=1) to use Ollama on another computer,
# for example http://host.docker.internal:11434. Only do this on a network you trust.
ALLOW_REMOTE_OLLAMA = os.environ.get("OLLAMA_ALLOW_REMOTE") == "1"


class SecurityError(Exception):
    pass


def check_ollama_url(url):
    """Raise SecurityError unless the URL is on this computer (or remote use is allowed)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SecurityError(f"Ollama URL must start with http:// or https://, got {url!r}")
    if parsed.hostname not in LOCAL_HOSTS and not ALLOW_REMOTE_OLLAMA:
        raise SecurityError(f"refusing to send patient text to {parsed.hostname} (not this computer); "
                            f"set OLLAMA_ALLOW_REMOTE=1 to allow it")


# ---------------------------------------------------------------------------
# 3. LLM MAY ONLY MAKE THINGS MORE CAUTIOUS
# ---------------------------------------------------------------------------
def safe_merge(llm_facts, keyword_facts):
    """
    Combine the two extractors, trusting the LLM less than the patient's own answers.
      - both agree                      -> keep
      - they disagree                   -> unknown (patient is asked)
      - only the keywords found it      -> keep
      - only the LLM found it, "yes"    -> keep (more cautious: can only lead to escalation)
      - only the LLM found it, "no"     -> unknown (patient is asked, so a red flag can't be skipped)
    Returns (merged_facts, list of facts dropped for safety).
    """
    merged, dropped = {}, []
    for fact in set(llm_facts) | set(keyword_facts):
        in_llm, in_kw = fact in llm_facts, fact in keyword_facts
        if in_llm and in_kw:
            if llm_facts[fact] == keyword_facts[fact]:
                merged[fact] = llm_facts[fact]
        elif in_kw:
            merged[fact] = keyword_facts[fact]
        elif llm_facts[fact] is True:
            merged[fact] = True
        else:
            dropped.append(fact)
    return merged, sorted(dropped)


# ---------------------------------------------------------------------------
# 4. TAMPER-EVIDENT AUDIT LOG
# ---------------------------------------------------------------------------
class AuditLog:
    """
    Every entry stores the hash of the previous entry, so the entries form a chain.
    If anyone edits, deletes or reorders an entry in the file, verify() finds the break.
    (This shows tampering; it can't stop someone deleting the whole file.)
    """
    GENESIS = "0" * 64

    def __init__(self, path=None):
        self.path = path
        self.entries = []
        self.last_hash = self._last_hash_in_file() if path else self.GENESIS

    @staticmethod
    def _hash(record):
        body = {k: v for k, v in record.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()

    def _last_hash_in_file(self):
        if not os.path.exists(self.path):
            return self.GENESIS
        last = self.GENESIS
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    def add(self, worker, task, result):
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "worker": worker, "task": task,
                  "result": str(result), "prev": self.last_hash}
        record["hash"] = self._hash(record)
        self.last_hash = record["hash"]
        self.entries.append(record)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    @classmethod
    def verify(cls, path):
        """Return (ok, message). Checks every entry's hash and its link to the one before."""
        prev = cls.GENESIS
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate((l for l in f if l.strip()), start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return False, f"entry {number} is not valid JSON"
                if record.get("prev") != prev:
                    return False, f"entry {number} does not follow the entry before it (deleted or reordered?)"
                if record.get("hash") != cls._hash(record):
                    return False, f"entry {number} has been changed"
                prev = record["hash"]
        return True, "audit log intact"
