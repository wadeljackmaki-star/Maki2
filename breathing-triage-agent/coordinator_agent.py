"""
Coordinator - Delegator - Worker architecture for the breathing triage agent
============================================================================
Coursework prototype. NOT a medical device.

Same logic as triage_agent.py, but organised as cooperating components:

    Coordinator  - owns the goal ("reach a safe triage decision") and decides the next step
    Delegator    - routes each task to the right worker, enforces safety preconditions,
                   and writes an audit log (who did what) for accountability
    Workers      - each does ONE job:
                     ExtractionWorker   patient text -> facts   (keywords now, LLM later)
                     QuestioningWorker  asks the patient one question
                     InferenceWorker    forward / backward chaining (the ONLY one that decides priority)
                     ExplanationWorker  rule trace -> plain English
                     AdviceWorker       triage level -> what to do next

All of these are plain Python classes, not separate LLM agents:
  - simple:        each class is a few lines and easy to test on its own
  - cheap:         no extra LLM calls, so it runs instantly and costs nothing
  - deterministic: same input -> same output, every time (important in healthcare)
Only the ExtractionWorker would use an LLM, so the LLM can never decide the priority.

Security (see security.py): input is limited and cleaned, the LLM can't skip a red-flag
question on its own, and the audit log is hash-chained so changes to it are detected.

Run it:          python coordinator_agent.py
Run the tests:   python coordinator_agent.py --test
Check the log:   python coordinator_agent.py --verify-log
"""

import sys
from security import AuditLog, clean_input
from triage_agent import (
    QUESTIONS, ADVICE, TEST_CASES,
    extract_facts, hybrid_extract, forward_chain, prove, ask_patient, ask_from,
)


# ---------------------------------------------------------------------------
# WORKERS - one job each
# ---------------------------------------------------------------------------
class ExtractionWorker:
    """The NEURAL part of the hybrid: a local LLM (Ollama) + keyword matcher.
    use_llm=False gives keywords only (used by the tests so they are repeatable)."""
    name = "ExtractionWorker"

    def __init__(self, use_llm=True):
        self.use_llm = use_llm

    def run(self, text):
        text, _ = clean_input(text)             # security: length limit, no control characters
        if self.use_llm:
            return hybrid_extract(text)
        return extract_facts(text), "keywords only"


class QuestioningWorker:
    name = "QuestioningWorker"

    def __init__(self, ask_function):
        self.ask_function = ask_function    # terminal input, or a dict of answers in tests

    def run(self, fact):
        return self.ask_function(fact)


class InferenceWorker:
    name = "InferenceWorker"

    def forward(self, facts):
        return forward_chain(facts)

    def backward(self, goal, facts, ask):
        return prove(goal, facts, ask)


class ExplanationWorker:
    name = "ExplanationWorker"

    def run(self, trace):
        lines = []
        for step in trace:
            if not step.startswith("Rule"):
                lines.append(step)
                continue
            # "Rule E4: a AND b  =>  c   (source: X)"  ->  "Because a and b, we conclude c (X)."
            body, source = step.split("(source:")
            conditions, conclusion = body.split(":", 1)[1].split("=>")
            conditions = conditions.strip().replace("_", " ").replace(" AND ", " and ")
            conclusion = conclusion.strip().replace("_", " ")
            lines.append(f"Because: {conditions}  ->  {conclusion}  ({source.strip(' )')})")
        return lines


class AdviceWorker:
    name = "AdviceWorker"

    def run(self, level):
        return ADVICE[level]


# ---------------------------------------------------------------------------
# DELEGATOR - routes tasks, checks preconditions, keeps an audit log
# ---------------------------------------------------------------------------
class SafetyError(Exception):
    pass


class Delegator:
    def __init__(self, ask_function, use_llm=True, confirm_function=None, audit_path=None):
        self.extractor = ExtractionWorker(use_llm)
        self.confirm_function = confirm_function
        self.questioner = QuestioningWorker(ask_function)
        self.inference = InferenceWorker()
        self.explainer = ExplanationWorker()
        self.adviser = AdviceWorker()
        self.audit_log = []                     # readable lines, for printing
        self.audit = AuditLog(audit_path)       # hash-chained copy, saved to a file if a path is given

    def log(self, worker, task, result):
        self.audit_log.append(f"{len(self.audit_log) + 1:>2}. {worker:<18} {task:<28} -> {result}")
        self.audit.add(worker, task, result)

    def delegate(self, task, facts=None, **kwargs):
        if task == "extract":
            _, warnings = clean_input(kwargs["text"])
            if warnings:
                self.log("Delegator", "clean input", ", ".join(warnings))
            result, method = self.extractor.run(kwargs["text"])
            self.log(self.extractor.name, f"extract [{method}]", result)
            # the patient checks what was understood; if they say it's wrong, start from nothing
            if result and self.confirm_function and not self.confirm_function(result):
                result = {}
                self.log(self.questioner.name, "confirm extracted facts", "patient said wrong -> cleared")

        elif task == "ask":
            result = self.questioner.run(kwargs["fact"])
            self.log(self.questioner.name, f"ask: {kwargs['fact']}", result)

        elif task == "forward_chain":
            result = self.inference.forward(facts)
            self.log(self.inference.name, "forward chaining", f"{len(result[1])} rule(s) fired")

        elif task == "prove":
            # questions the inference worker needs are delegated to the questioning worker
            ask = lambda fact: self.delegate("ask", fact=fact)
            result = self.inference.backward(kwargs["goal"], facts, ask)
            self.log(self.inference.name, f"prove: {kwargs['goal']}", result[0])

        elif task == "explain":
            result = self.explainer.run(kwargs["trace"])
            self.log(self.explainer.name, "explain reasoning", f"{len(result)} line(s)")

        elif task == "advise":
            level = kwargs["level"]
            # SAFETY GATE: never give ROUTINE advice unless the logic engine has PROVEN
            # that both "emergency" and "urgent" are false (not just unknown)
            if level == "ROUTINE":
                not_ruled_out = [g for g in ("emergency", "urgent") if facts.get(g) is not False]
                if not_ruled_out:
                    self.log("Delegator", "BLOCKED routine advice", f"not ruled out: {not_ruled_out}")
                    raise SafetyError(f"Not ruled out: {not_ruled_out}")
            result = self.adviser.run(level)
            self.log(self.adviser.name, f"advise: {level}", "done")

        else:
            raise ValueError(f"Unknown task: {task}")
        return result


# ---------------------------------------------------------------------------
# COORDINATOR - owns the goal and decides what happens next
# ---------------------------------------------------------------------------
class Coordinator:
    def __init__(self, ask_function, use_llm=True, confirm_function=None, audit_path=None):
        self.delegator = Delegator(ask_function, use_llm, confirm_function, audit_path)

    def run(self, text):
        d = self.delegator

        # Step 1: understand the patient's own words
        facts = d.delegate("extract", text=text)

        # Step 2: quick check for obvious emergencies
        facts, fired = d.delegate("forward_chain", facts=facts)
        if facts.get("emergency") is True:
            return self.finish("EMERGENCY", fired, facts)

        # Step 3: is this a breathing problem at all?
        if "breathless" not in facts:
            facts["breathless"] = d.delegate("ask", fact="breathless")
        if facts["breathless"] is not True:
            return self.finish("OUT OF SCOPE", ["Patient did not report a breathing problem."], facts)

        # Step 4: goal-driven questioning, most serious level first
        for level in ["emergency", "urgent"]:
            value, trace = d.delegate("prove", facts=facts, goal=level)
            if value is True:
                return self.finish(level.upper(), trace or fired, facts)
            if value is None:
                return self.finish(level.upper(), [f"Could not rule out {level}: some answers were "
                                                   f"'not sure', so the system escalates to be safe."], facts)

        # Step 5: nothing serious found
        return self.finish("ROUTINE", ["No emergency or urgent rule fired, and every red-flag "
                                       "question was answered 'no'."], facts)

    def finish(self, level, trace, facts):
        explanation = self.delegator.delegate("explain", trace=trace)
        try:
            advice = self.delegator.delegate("advise", facts=facts, level=level)
        except SafetyError:
            level, advice = "URGENT", ADVICE["URGENT"]      # fall back to the safer level
        return level, advice, explanation


# ---------------------------------------------------------------------------
# MAIN + TESTS
# ---------------------------------------------------------------------------
def confirm_with_patient(facts):
    print("\nI understood:")
    for fact, value in facts.items():
        print(f"  - {QUESTIONS[fact]}  ->  {'yes' if value else 'no'}")
    return input("Is that right? (yes / no): ").strip().lower() in ("y", "yes")


AUDIT_PATH = "triage_audit_log.jsonl"


def main():
    print("Breathing Problems Triage Assistant  (coursework prototype - NOT medical advice)")
    print("If you think your life is in danger, call 999 now.\n")
    text = input("Describe your breathing problem in your own words:\n> ")
    coordinator = Coordinator(ask_patient, use_llm=True, confirm_function=confirm_with_patient,
                              audit_path=AUDIT_PATH)
    level, advice, explanation = coordinator.run(text)

    print(f"\nTRIAGE RESULT: {level}\nADVICE: {advice}\n\nWhy:")
    for line in explanation:
        print("  " + line)
    print("\nAudit log (which component did what):")
    for entry in coordinator.delegator.audit_log:
        print("  " + entry)
    print(f"\n(Audit log saved to {AUDIT_PATH}. Check it with: python coordinator_agent.py --verify-log)")


def run_tests():
    passed = 0
    for name, text, answers, expected in TEST_CASES:
        coordinator = Coordinator(ask_from(answers), use_llm=False)
        level, advice, explanation = coordinator.run(text)
        ok = level == expected
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {level}, expected {expected}")
    print(f"\n{passed}/{len(TEST_CASES)} tests passed")

    # show the safety gate working on its own
    d = Delegator(ask_from({}), use_llm=False)
    try:
        d.delegate("advise", facts={"breathless": True}, level="ROUTINE")
        print("[FAIL] safety gate did not block ROUTINE advice")
    except SafetyError:
        print("[PASS] safety gate blocked ROUTINE advice when red flags were unanswered")

    print("\nExample audit log (severe asthma case):")
    c = Coordinator(ask_from({}), use_llm=False)
    c.run("I have asthma and I'm short of breath, I can't finish sentences")
    for entry in c.delegator.audit_log:
        print("  " + entry)


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_tests()
    elif "--verify-log" in sys.argv:
        print(AuditLog.verify(AUDIT_PATH)[1])
    else:
        main()
