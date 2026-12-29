#!/usr/bin/env python3
"""test_profile.py URL (A | B): set A (12 varied prompts, sampled, thinking on) to collect a routing profile through a server run with
NH_ROUTES; set B (6 other prompts, greedy, thinking on) to measure write speed - greedy, so two runs write the same text."""
import json
import sys
import time
import urllib.request

U = sys.argv[1] + "/v1/chat/completions"
A = [
    "A train leaves at 9:40 and travels 237 km at 79 km/h. A second train leaves the same station at 10:05 at 95 km/h on the same track. When and where does the second catch the first?",
    "Write a Python function that merges overlapping intervals, with a few tests. Explain its complexity.",
    "Explain how a Mamba-2 state space layer differs from attention, for someone who knows transformers.",
    "My sourdough is dense and flat. Walk me through what could be wrong and how to fix it.",
    "Prove that the square root of 2 is irrational, then explain the idea in plain words.",
    "Summarize the causes of the 1929 stock market crash and what policy changed afterwards.",
    "Write a bash script that finds the 10 largest files under a directory and prints them human-readable, skipping .git.",
    "What are good ways to lower a home's heating bill in Minnesota in winter? Be specific.",
    "Translate to French and to German: 'The meeting moved to Thursday because the projector broke.' Then explain one grammar point in each.",
    "Design a small SQL schema for a library: books, copies, members, loans. Include the CREATE TABLE statements.",
    "I have 3 red, 4 blue and 5 green marbles. I draw 3 without replacement. What is the chance they are all different colors? Show the steps.",
    "Write a short story (about 200 words) about a lighthouse keeper who finds a radio that talks back.",
]
B = [
    "A rectangle's perimeter is 46 cm and its diagonal is 17 cm. Find its sides, showing the work.",
    "Write a C function that reverses a singly linked list in place, and explain it line by line.",
    "Why does ice float? Explain the hydrogen bonding involved.",
    "Plan a three-day trip to Duluth in October for someone who likes hiking and good food.",
    "What is the difference between a process and a thread? Give examples where each is the better choice.",
    "Solve: 2x + 3y = 12 and 5x - y = 13. Then check the answer.",
]


def ask(prompt, greedy):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1200}
    if greedy:
        body["temperature"] = 0
    req = urllib.request.Request(U, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["usage"]["completion_tokens"], r["timings"]["predicted_ms"]


which = sys.argv[2]
tot_n = tot_ms = 0
for p in (A if which == "A" else B):
    n, ms = ask(p, which == "B")
    tot_n += n
    tot_ms += ms
    print(f"  {n:5d} tokens {n / ms * 1000:6.1f} tok/s  {p[:60]!r}", flush=True)
print(f"set {which}: {tot_n} tokens written at {tot_n / tot_ms * 1000:.1f} tok/s overall")
