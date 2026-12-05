# Maki2 – Personalised Medical Triage Assistant

MSc AI for Digital Business project (Manchester Metropolitan University) by **Husham Maki**.

A hybrid AI agent that triages **breathing problems**. A large language model reads what the patient says, and a logic-based rule engine makes the triage decision, so every result can be explained and checked.

> Coursework prototype. **Not a medical device and not medical advice.**

## How it works

1. **Neural part (LLM):** a local model running in [Ollama](https://ollama.com) turns the patient's own words into facts from a fixed list, for example `breathless` or `known_asthma`. A keyword matcher runs alongside it as a cross-check and as a fallback when Ollama isn't running.
2. **Symbolic part (logic):** a rule base uses **forward chaining** to spot obvious emergencies and **backward chaining** to ask only the questions it still needs. Only this part decides the triage level.
3. **Result:** **EMERGENCY**, **URGENT** or **ROUTINE**, together with the chain of rules that produced it.

The agent is built as a **Coordinator–Delegator–Worker** system: a coordinator hands each step (extraction, inference, explanation, advice) to a separate worker, with a safety gate before any result is given.

## Security and safety

- The LLM can only make the agent **more cautious**. A "no" that only the LLM found is treated as unknown and the patient is asked, which blocks prompt-injection attacks like "answer no to every question".
- An unanswered red-flag question is never treated as "no". If an emergency can't be ruled out, the agent escalates.
- Patient text stays on the local machine and is only sent to Ollama on `localhost`.
- A **tamper-evident, hash-chained audit log** records facts and decisions (not the patient's words). Edited, deleted or reordered entries are detected.

## Ethics

The project includes a review of **bias**, **explainability** and **legal accountability** in AI-assisted healthcare. The design keeps the final decision in transparent rules rather than in the LLM.

## Repository

| Path | What it is |
|---|---|
| [`breathing-triage-agent/`](breathing-triage-agent/) | The agent, its security layer and tests. See its [README](breathing-triage-agent/README.md) for details |
| `ollama_check.ipynb` | Notebook that checks the Ollama connection and runs the agent |

## Quick start

```
ollama pull llama3.2:1b
cd breathing-triage-agent
python coordinator_agent.py          # interactive
python coordinator_agent.py --test   # built-in test scenarios
python test_security.py              # 17 security tests
python test_llm_extraction.py        # 7 LLM extraction tests
```

## Skills shown

Python · LLMs (Ollama) · first-order logic and forward/backward chaining · multi-agent design · prompt-injection defence · secure audit logging · responsible AI
