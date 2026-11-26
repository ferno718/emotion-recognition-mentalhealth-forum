"""
Generates a synthetic, forum-style, emotion-labeled dataset so the whole
project (training + app) works out of the box, with no internet access
and no external dataset download.

This is a *fallback / demo* dataset. For your actual coursework, swap it
for the real GoEmotions-derived dataset produced by download_dataset.py
(recommended) — see README.md.

Outputs:
  data/processed_emotions.csv     -> flat (text, emotion) rows for training
  data/sample_forum_threads.csv   -> multi-message threads for trajectory demo
"""

import random
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from emotion_taxonomy import EMOTION_LABELS  # noqa: E402

random.seed(42)

# ---------------------------------------------------------------------
# 1) Sentence templates per emotion, written in a peer-support-forum
#    register (first-person, informal, about coping/relationships/work
#    /health/school — NOT about any specific real person or event).
# ---------------------------------------------------------------------
TEMPLATES = {
    "sadness": [
        "I've been feeling really down since the breakup, nothing feels worth doing.",
        "I cried again last night, I just feel so empty lately.",
        "Some days I can't even get out of bed, everything feels heavy.",
        "I miss how things used to be before everything fell apart.",
        "It feels like no matter what I do, I keep losing people I care about.",
        "I feel so alone even when I'm surrounded by people.",
        "I keep replaying the loss in my head and it just hurts.",
        "Honestly I just feel numb and tired all the time now.",
    ],
    "fear_anxiety": [
        "My heart is racing just thinking about the appointment tomorrow.",
        "I'm terrified that things are going to get worse and I can't stop the thoughts.",
        "What if I mess this up like last time, I can't stop worrying.",
        "I keep overthinking every message I send, scared I'll say the wrong thing.",
        "The panic hits out of nowhere and I don't know how to make it stop.",
        "I'm so nervous about going back to work after being off for so long.",
        "I can't shake this feeling that something bad is about to happen.",
        "Just the thought of the exam makes my hands shake.",
    ],
    "anger": [
        "I'm so frustrated that nobody in my family takes this seriously.",
        "It makes me furious when people dismiss what I'm going through.",
        "I'm tired of being let down by people who say they care.",
        "Why does it feel like I have to fight for basic respect at work.",
        "I snapped at my roommate again and I hate that I lose my temper like this.",
        "It's infuriating watching the same excuses over and over.",
        "I'm annoyed that my therapist cancelled again with no notice.",
        "I feel so wronged by how that conversation went.",
    ],
    "joy": [
        "I actually laughed for the first time in weeks today, it felt amazing.",
        "I got through the whole week without a panic attack, small win but I'm thrilled!",
        "We celebrated my sobriety milestone and I felt so light and happy.",
        "I finally finished the project I'd been avoiding and it feels great.",
        "Today was genuinely a good day, I feel like myself again.",
        "I'm so excited, I got the job I interviewed for last week!",
        "Went for a walk in the sun and it honestly lifted my whole mood.",
        "I'm relieved the results came back clear, I can finally breathe.",
    ],
    "gratitude": [
        "Thank you all so much for listening, this community means a lot to me.",
        "I really appreciate everyone checking in on me this week.",
        "I'm grateful this forum exists, I don't know where I'd be without it.",
        "Thanks for the advice yesterday, it actually helped me get through today.",
        "I want to thank whoever replied last night, your words really stuck with me.",
        "So thankful for my therapist, she's been amazing through all of this.",
        "Appreciate you all more than you know, this space keeps me going.",
        "Thank you for being patient with me while I figure this out.",
    ],
    "love_support": [
        "Sending you so much strength, you are not alone in this.",
        "I'm proud of you for reaching out, that takes real courage.",
        "We're all here for you, please keep talking to us.",
        "You matter, and I'm really glad you posted this today.",
        "Take care of yourself, we care about how you're doing.",
        "I know it's hard right now but I believe in you.",
        "Sending hugs, I hope tonight is a little easier for you.",
        "You've supported so many of us here, let us support you now.",
    ],
    "hope": [
        "I think things might finally be turning around for me.",
        "I'm starting to believe I can actually get through this.",
        "Slowly but surely I feel like I'm getting my life back.",
        "I have a good feeling about starting the new treatment plan.",
        "Maybe it won't always feel this heavy, I want to believe that.",
        "I'm looking forward to therapy this week, I think it'll help.",
        "Small steps, but I really think I'm moving in the right direction.",
        "I'm hopeful that next month will be better than this one.",
    ],
    "surprise": [
        "Wait, I didn't expect the appointment to go that well, honestly shocked.",
        "I'm surprised how much just writing this down helped me process it.",
        "Didn't see that reply coming, it really caught me off guard.",
        "I'm confused about what the doctor meant, can anyone help explain?",
        "Huh, I never realized how much that memory was affecting me until now.",
        "That's not the outcome I expected at all, still processing it.",
        "I was surprised how calm I felt walking out of the session.",
        "Not gonna lie, that comment came out of nowhere.",
    ],
    "neutral": [
        "Just checking in, had a fairly normal day today.",
        "Went to my appointment, nothing major to report.",
        "Has anyone else tried journaling before bed, wondering if it helps.",
        "Update: still on the same medication, no changes this week.",
        "Just posting to keep myself accountable, logging in daily this month.",
        "Reading through old posts here, there's a lot of good advice.",
        "Following up on my post from last week, things are about the same.",
        "Does anyone know a good book on coping strategies?",
    ],
}

AUTHOR_ROLES = ["seeker", "peer"]


def generate_flat_dataset(n_per_class=60):
    """Flat (text, emotion) rows, resampled with light variation, for training."""
    rows = []
    connectors = ["", "Honestly, ", "I guess ", "To be real, ", "Update: ", "So, "]
    for emotion in EMOTION_LABELS:
        base_sentences = TEMPLATES[emotion]
        for i in range(n_per_class):
            sentence = random.choice(base_sentences)
            prefix = random.choice(connectors)
            text = (prefix + sentence) if prefix else sentence
            rows.append({"text": text, "emotion": emotion})
    random.shuffle(rows)
    return rows


# ---------------------------------------------------------------------
# 2) Simulated support threads: each thread follows a rough emotional
#    arc (e.g. distress -> support -> hope) so the trajectory-analysis
#    part of the app has something meaningful to visualize.
# ---------------------------------------------------------------------
ARCS = [
    ["sadness", "sadness", "love_support", "fear_anxiety", "love_support", "hope", "gratitude"],
    ["fear_anxiety", "fear_anxiety", "love_support", "hope", "hope", "joy"],
    ["anger", "sadness", "love_support", "love_support", "hope", "gratitude"],
    ["neutral", "sadness", "fear_anxiety", "love_support", "hope", "joy", "gratitude"],
    ["sadness", "anger", "sadness", "love_support", "hope", "hope"],
    ["surprise", "fear_anxiety", "love_support", "hope", "joy", "gratitude"],
]


def generate_threads(n_threads=24):
    rows = []
    for t in range(n_threads):
        arc = random.choice(ARCS)
        thread_id = f"thread_{t+1:03d}"
        for order, emotion in enumerate(arc, start=1):
            text = random.choice(TEMPLATES[emotion])
            role = "seeker" if order == 1 or random.random() < 0.35 else "peer"
            rows.append({
                "thread_id": thread_id,
                "message_order": order,
                "author_role": role,
                "text": text,
                "emotion": emotion,  # ground-truth label, for demo/eval only
            })
    return rows


def main():
    out_dir = os.path.dirname(__file__)

    flat_rows = generate_flat_dataset(n_per_class=60)
    flat_path = os.path.join(out_dir, "processed_emotions.csv")
    with open(flat_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "emotion"])
        writer.writeheader()
        writer.writerows(flat_rows)
    print(f"Wrote {len(flat_rows)} rows -> {flat_path}")

    thread_rows = generate_threads(n_threads=24)
    thread_path = os.path.join(out_dir, "sample_forum_threads.csv")
    with open(thread_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["thread_id", "message_order", "author_role", "text", "emotion"]
        )
        writer.writeheader()
        writer.writerows(thread_rows)
    print(f"Wrote {len(thread_rows)} rows -> {thread_path}")


if __name__ == "__main__":
    main()
