# Breathing Problems Triage Agent

Coursework prototype of a hybrid medical triage agent. **Not a medical device and not medical advice.**

- A patient describes their breathing problem in their own words.
- The text is turned into logical facts (keyword extractor for now; `llm_extract()` is where an LLM plugs in).
- **Forward chaining** spots obvious emergencies straight away.
- **Backward chaining** works back from the goals "emergency?" and "urgent?" and asks only the questions it still needs.
- The result (EMERGENCY / URGENT / ROUTINE) is printed with the chain of rules that produced it.

Facts are three-valued (yes / no / not sure). An unanswered red flag is never treated as "no": if an emergency can't be ruled out, the system escalates.

## Run

```
python triage_agent.py          # interactive
python triage_agent.py --test   # run the test scenarios
```

Only the Python standard library is needed.

The rules are illustrative and need checking against NHS guidance and the BTS/SIGN asthma guideline.
