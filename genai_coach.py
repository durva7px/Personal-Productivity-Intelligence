"""Grounded GenAI layer: an LLM narrates the statistical results, and a faithfulness check verifies every
number in the narrative traces back to results.json. (Needs ANTHROPIC_API_KEY; not run in the build sandbox.)"""
import json, re
from dotenv import load_dotenv
load_dotenv()  # reads ANTHROPIC_API_KEY from .env
from anthropic import Anthropic
R = json.load(open("results.json"))
FACTS = {"window": [R["meta"]["start"], R["meta"]["end"]], "productive_share_pct": R["meta"]["prevalence"],
         "peak_hour": R["by_hour"].index(max(R["by_hour"])), "peak_hour_pct": max(R["by_hour"]),
         "champion": R["champion"], "models": R["models"], "importance": R["importance"], "sleep_corr": R["corr"],
         "clusters": R["clusters"]}
def nums(x): return set(re.findall(r"\d+\.?\d*", json.dumps(x)))
SYSTEM = ("You are a careful analyst. Write a 150-word weekly reflection using ONLY the numbers in FACTS. "
          "State uncertainty (CIs, small n). Never claim causation. Never invent numbers.")
def narrate():
    msg = Anthropic().messages.create(model="claude-sonnet-5-5", max_tokens=4000, system=SYSTEM,
                                      messages=[{"role": "user", "content": f"FACTS:\n{json.dumps(FACTS)}"}])
    return "".join(b.text for b in msg.content if b.type == "text")
def faithfulness(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # "1,334" -> "1334"
    bad = sorted(n for n in set(re.findall(r"\d+(?:\.\d+)?", text)) - nums(FACTS) if len(n) > 1)
    return {"unsupported_numbers": bad, "faithful": not bad}
if __name__ == "__main__":
    out = narrate(); print(out); print(faithfulness(out))
