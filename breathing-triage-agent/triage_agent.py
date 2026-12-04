"""
Breathing Problems Triage Agent - coursework prototype
======================================================
NOT a medical device. For educational use only.

How it works:
  1. The patient describes their problem in their own words.
  2. extract_facts() turns that text into logical facts (propositions).
     (A simple keyword version is used here. Swap in an LLM later - see llm_extract().)
  3. FORWARD CHAINING runs on those facts to spot obvious emergencies straight away.
  4. BACKWARD CHAINING starts from the goal ("emergency?", then "urgent?") and asks
     the patient only the questions it still needs answered.
  5. The system prints the triage level AND the chain of rules that led to it.

Facts are three-valued:  True (yes)  /  False (no)  /  None (unknown / not sure)
An unknown fact is NOT treated as False (no "closed-world assumption").

Run it:            python triage_agent.py
Run the tests:     python triage_agent.py --test
"""

import sys


# ---------------------------------------------------------------------------
# 1. QUESTIONS for every base fact (facts the patient can tell us)
# ---------------------------------------------------------------------------
QUESTIONS = {
    "breathless":              "Are you having difficulty breathing or feeling short of breath?",
    "blue_or_grey_lips":       "Are your lips, tongue or face turning blue or grey?",
    "confused_or_drowsy":      "Are you feeling confused, very drowsy, or finding it hard to stay awake?",
    "cannot_finish_sentences": "Are you too breathless to finish a sentence?",
    "face_or_throat_swelling": "Is your face, lips, tongue or throat swelling?",
    "sudden_onset":            "Did the breathlessness come on suddenly (within minutes)?",
    "chest_pain":              "Do you have chest pain or chest tightness?",
    "spo2_below_92":           "If you have a pulse oximeter, is your oxygen reading below 92%?",
    "known_asthma":            "Do you have asthma?",
    "known_copd":              "Do you have COPD (chronic obstructive pulmonary disease)?",
    "inhaler_not_helping":     "Is your reliever inhaler not helping, or needed more than every 4 hours?",
    "worse_than_usual":        "Is your breathing much worse than your usual?",
    "coughing_blood":          "Are you coughing up blood?",
    "one_leg_swollen":         "Is one of your legs swollen, red or painful?",
    "fever":                   "Do you have a high temperature (fever)?",
    "worsening_over_days":     "Has your breathing been getting worse over the last few days?",
}


# ---------------------------------------------------------------------------
# 2. KNOWLEDGE BASE - rules as simple Horn clauses:  IF all conditions THEN conclusion
#    Rules are ILLUSTRATIVE. Check every rule against your sources before submitting.
# ---------------------------------------------------------------------------
RULES = [
    # --- intermediate conclusions (show multi-step chaining) ---
    {"id": "D1", "if": ["face_or_throat_swelling", "breathless"], "then": "possible_anaphylaxis",
     "source": "NHS: anaphylaxis"},
    {"id": "D2", "if": ["known_asthma", "cannot_finish_sentences"], "then": "severe_asthma_attack",
     "source": "BTS/SIGN asthma guideline: acute severe asthma"},
    {"id": "D3", "if": ["sudden_onset", "chest_pain", "breathless"], "then": "possible_cardiac_or_clot",
     "source": "NHS: shortness of breath - call 999"},
    {"id": "D4", "if": ["one_leg_swollen", "breathless"], "then": "possible_clot",
     "source": "NHS: pulmonary embolism"},

    # --- EMERGENCY (call 999) ---
    {"id": "E1", "if": ["blue_or_grey_lips"], "then": "emergency", "source": "NHS: call 999"},
    {"id": "E2", "if": ["confused_or_drowsy", "breathless"], "then": "emergency", "source": "NHS: call 999"},
    {"id": "E3", "if": ["possible_anaphylaxis"], "then": "emergency", "source": "NHS: anaphylaxis"},
    {"id": "E4", "if": ["severe_asthma_attack"], "then": "emergency", "source": "BTS/SIGN asthma guideline"},
    {"id": "E5", "if": ["possible_cardiac_or_clot"], "then": "emergency", "source": "NHS: call 999"},
    {"id": "E6", "if": ["spo2_below_92"], "then": "emergency", "source": "BTS/SIGN: SpO2 < 92% life-threatening"},

    # --- URGENT (same day: NHS 111 / urgent GP) ---
    {"id": "U1", "if": ["coughing_blood"], "then": "urgent", "source": "NHS: coughing up blood"},
    {"id": "U2", "if": ["known_asthma", "inhaler_not_helping"], "then": "urgent", "source": "NHS: asthma attack"},
    {"id": "U3", "if": ["known_copd", "worse_than_usual"], "then": "urgent", "source": "NHS: COPD flare-up"},
    {"id": "U4", "if": ["possible_clot"], "then": "urgent", "source": "NHS: pulmonary embolism"},
    {"id": "U5", "if": ["fever", "worsening_over_days"], "then": "urgent", "source": "NHS: chest infection"},
]

ADVICE = {
    "EMERGENCY": "Call 999 or go to A&E now.",
    "URGENT":    "Get medical help today: call NHS 111 or your GP for an urgent appointment.",
    "ROUTINE":   "Book a GP appointment. If your breathing gets worse, call NHS 111, or 999 in an emergency.",
    "OUT OF SCOPE": "This assistant only handles breathing problems. Please contact NHS 111 for advice.",
}


# ---------------------------------------------------------------------------
# 3. FACT EXTRACTION (text -> propositions)
# ---------------------------------------------------------------------------
KEYWORDS = {
    "breathless":              ["short of breath", "can't breathe", "cant breathe", "breathless",
                                "difficulty breathing", "struggling to breathe", "hard to breathe"],
    "blue_or_grey_lips":       ["blue lips", "lips are blue", "grey lips", "lips are grey", "turning blue"],
    "confused_or_drowsy":      ["confused", "drowsy", "can't stay awake"],
    "cannot_finish_sentences": ["can't finish sentences", "cannot finish sentences", "can't talk", "can't speak"],
    "face_or_throat_swelling": ["swollen throat", "throat swelling", "face swelling", "swollen face",
                                "swollen lips", "swollen tongue"],
    "sudden_onset":            ["suddenly", "sudden", "out of nowhere"],
    "chest_pain":              ["chest pain", "chest hurts", "tight chest", "chest tightness", "chest is tight"],
    "known_asthma":            ["asthma", "asthmatic"],
    "known_copd":              ["copd"],
    "inhaler_not_helping":     ["inhaler isn't helping", "inhaler is not helping", "inhaler not working",
                                "inhaler isn't working"],
    "coughing_blood":          ["coughing blood", "coughing up blood", "blood when i cough"],
    "one_leg_swollen":         ["swollen leg", "leg is swollen", "calf pain", "leg pain"],
    "fever":                   ["fever", "high temperature"],
    "worsening_over_days":     ["getting worse", "worse over", "for days", "few days"],
}
NEGATIONS = ["no ", "not ", "don't", "dont", "haven't", "never", "without"]
CLAUSE_BREAKS = [",", ".", ";", " but ", " and "]


def extract_facts(text):
    """Very simple keyword extractor. Returns e.g. {"breathless": True, "fever": False}."""
    text = " " + text.lower() + " "
    facts = {}
    for fact, phrases in KEYWORDS.items():
        for phrase in phrases:
            pos = text.find(phrase)
            if pos == -1:
                continue
            # only look for a negation word in the SAME clause, just before the phrase
            before = text[:pos]
            for brk in CLAUSE_BREAKS:
                if brk in before:
                    before = before[before.rfind(brk) + len(brk):]
            negated = any(neg in " " + before for neg in NEGATIONS)
            facts[fact] = not negated
            break
    return facts


def llm_extract(text):
    """
    Where the LLM plugs in. The LLM must ONLY use the fixed fact names, and
    must say "unknown" (null) rather than guess. Example prompt below - send it to
    the LLM of your choice, then parse the JSON it returns with json.loads().
    """
    prompt = (
        "You are extracting symptoms for a triage system. Read the patient's message and "
        "return ONLY a JSON object. Allowed keys: " + ", ".join(QUESTIONS) + ". "
        "Use true if the patient clearly says they have it, false if they clearly say they don't, "
        "and leave the key out if they don't mention it. Do not guess.\n\n"
        "Patient message: " + text
    )
    raise NotImplementedError("Send this prompt to an LLM and return json.loads(reply):\n" + prompt)


# ---------------------------------------------------------------------------
# 4. FORWARD CHAINING - data-driven: fire every rule whose conditions are all True
# ---------------------------------------------------------------------------
def forward_chain(facts):
    facts = dict(facts)
    fired = []
    changed = True
    while changed:
        changed = False
        for rule in RULES:
            if facts.get(rule["then"]) is True:
                continue
            if all(facts.get(cond) is True for cond in rule["if"]):
                facts[rule["then"]] = True
                fired.append(explain(rule))
                changed = True
    return facts, fired


# ---------------------------------------------------------------------------
# 5. BACKWARD CHAINING - goal-driven: work back from a goal, ask only what is needed
#    Returns (value, trace) where value is True / False / None (unknown)
# ---------------------------------------------------------------------------
def prove(goal, facts, ask):
    if goal in facts:                       # already known
        return facts[goal], []

    rules = [r for r in RULES if r["then"] == goal]
    if not rules:                           # a base fact -> ask the patient
        facts[goal] = ask(goal)
        return facts[goal], []

    result = False
    for rule in rules:
        value, trace = prove_rule(rule, facts, ask)
        if value is True:
            facts[goal] = True
            return True, trace
        if value is None:
            result = None                   # couldn't rule this rule out
    facts[goal] = result
    return result, []


def prove_rule(rule, facts, ask):
    trace = []
    unknown = False
    for cond in rule["if"]:
        value, sub_trace = prove(cond, facts, ask)
        if value is False:
            return False, []                # one False condition -> rule fails
        if value is None:
            unknown = True                  # keep checking: a later False still fails it
        else:
            trace += sub_trace
    if unknown:
        return None, []
    trace.append(explain(rule))
    return True, trace


def explain(rule):
    return f"Rule {rule['id']}: {' AND '.join(rule['if'])}  =>  {rule['then']}   (source: {rule['source']})"


# ---------------------------------------------------------------------------
# 6. TRIAGE DECISION (safety first: check the most serious level first)
# ---------------------------------------------------------------------------
def triage(facts, ask):
    facts = dict(facts)

    # Step A: forward chaining on what the patient already told us
    facts, fired = forward_chain(facts)
    if facts.get("emergency") is True:
        return "EMERGENCY", fired, facts

    # Step B: is this in scope?
    if "breathless" not in facts:
        facts["breathless"] = ask("breathless")
    if facts["breathless"] is not True:
        return "OUT OF SCOPE", ["Patient did not report a breathing problem."], facts

    # Step C: backward chaining, most serious goal first
    for level in ["emergency", "urgent"]:
        value, trace = prove(level, facts, ask)
        if value is True:
            # if forward chaining already proved it, use that trace instead
            return level.upper(), trace or fired, facts
        if value is None:
            # DESIGN CHOICE (discuss in your report): if a red flag can't be ruled out, escalate.
            return level.upper(), [f"Could not rule out {level}: some answers were 'not sure', "
                                   f"so the system escalates to be safe."], facts

    return "ROUTINE", ["No emergency or urgent rule fired, and every red-flag question was answered 'no'."], facts


# ---------------------------------------------------------------------------
# 7. WAYS OF ANSWERING QUESTIONS
# ---------------------------------------------------------------------------
def ask_patient(fact):
    """Ask in the terminal. Accepts yes / no / not sure."""
    while True:
        answer = input(f"  {QUESTIONS[fact]} (yes / no / not sure): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        if answer in ("not sure", "unsure", "?", "dont know", "don't know"):
            return None
        print("  Please answer yes, no or not sure.")


def ask_from(answers):
    """For automated tests: answers come from a dict; anything missing = 'not sure'."""
    return lambda fact: answers.get(fact)


# ---------------------------------------------------------------------------
# 8. MAIN PROGRAM
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Breathing Problems Triage Assistant  (coursework prototype - NOT medical advice)")
    print("If you think your life is in danger, call 999 now.")
    print("=" * 70)

    text = input("\nPlease describe your breathing problem in your own words:\n> ")
    facts = extract_facts(text)

    if facts:
        print("\nI understood:")
        for fact, value in facts.items():
            print(f"  - {fact}: {'yes' if value else 'no'}")
        if input("Is that right? (yes / no): ").strip().lower() not in ("y", "yes"):
            print("OK, I'll ask you each question instead.")
            facts = {}

    print("\nI need to ask a few questions:")
    level, trace, _ = triage(facts, ask_patient)

    print("\n" + "=" * 70)
    print(f"TRIAGE RESULT: {level}")
    print(f"ADVICE: {ADVICE[level]}")
    print("\nWhy (reasoning chain):")
    for step in trace:
        print("  " + step)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 9. TESTS - patient scenarios with the expected answer
# ---------------------------------------------------------------------------
TEST_CASES = [
    ("Anaphylaxis", "I can't breathe and my throat swelling started after eating peanuts", {}, "EMERGENCY"),
    ("Severe asthma", "I have asthma and I'm short of breath, I can't finish sentences", {}, "EMERGENCY"),
    ("Asthma, inhaler failing", "I'm asthmatic and short of breath, my inhaler isn't helping",
     {"cannot_finish_sentences": False, "blue_or_grey_lips": False, "confused_or_drowsy": False,
      "face_or_throat_swelling": False, "sudden_onset": False, "spo2_below_92": False}, "URGENT"),
    ("Chest infection", "I've been short of breath with a fever and it's getting worse",
     {"blue_or_grey_lips": False, "confused_or_drowsy": False, "face_or_throat_swelling": False,
      "known_asthma": False, "sudden_onset": False, "spo2_below_92": False,
      "coughing_blood": False, "known_copd": False, "one_leg_swollen": False}, "URGENT"),
    ("Mild, all red flags 'no'", "I get a bit breathless on the stairs",
     {q: False for q in QUESTIONS if q != "breathless"}, "ROUTINE"),
    ("Red flag unknown -> escalate", "I'm short of breath",
     {q: False for q in QUESTIONS if q not in ("breathless", "blue_or_grey_lips")}, "EMERGENCY"),
    ("Negation handling", "I have no chest pain but I'm short of breath and coughing up blood",
     {q: False for q in QUESTIONS if q not in ("breathless", "chest_pain", "coughing_blood")}, "URGENT"),
    ("Not a breathing problem", "I've hurt my ankle", {"breathless": False}, "OUT OF SCOPE"),
]


def run_tests():
    passed = 0
    for name, text, answers, expected in TEST_CASES:
        facts = extract_facts(text)
        level, trace, _ = triage(facts, ask_from(answers))
        ok = level == expected
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {level}, expected {expected}")
        for step in trace:
            print("        " + step)
    print(f"\n{passed}/{len(TEST_CASES)} tests passed")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_tests()
    else:
        main()
