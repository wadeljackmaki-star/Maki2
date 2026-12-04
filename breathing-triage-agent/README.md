# Breathing Problems Triage Agent

Coursework prototype of a hybrid (LLM + logic) medical triage agent. **Not a medical device and not medical advice.**

## How it works

- **Neural part:** a local LLM (Ollama) reads the patient's own words and turns them into facts from a fixed list. A keyword matcher runs alongside it. If the two disagree about a fact, it is left unknown and the patient is asked. If Ollama isn't running, the keyword matcher is used on its own.
- **Symbolic part:** a rule base with **forward chaining** (spots obvious emergencies) and **backward chaining** (works back from "emergency?" and "urgent?" and asks only the questions it still needs). Only this part decides the triage level.
- Facts are three-valued (yes / no / not sure). An unanswered red flag is never treated as "no": if an emergency can't be ruled out, the system escalates.
- The result (EMERGENCY / URGENT / ROUTINE) comes with the chain of rules that produced it.

## Files

| File | What it is |
|---|---|
| `triage_agent.py` | Rule base, LLM + keyword extraction, forward/backward chaining |
| `coordinator_agent.py` | Coordinator-Delegator-Worker version, with a safety gate and an audit log |
| `test_llm_extraction.py` | Tests the Ollama code using a fake local server (no Ollama needed) |

## Run

```
ollama pull llama3.2:1b              # once, any model works
python coordinator_agent.py          # interactive
python coordinator_agent.py --test   # test scenarios (keywords only, repeatable)
python test_llm_extraction.py        # LLM extraction tests
```

Only the Python standard library is needed. Settings match `ollama_check.ipynb`; change them with
the `OLLAMA_URL` and `OLLAMA_MODEL` environment variables.

The rules are illustrative and need checking against NHS guidance and the BTS/SIGN asthma guideline.
