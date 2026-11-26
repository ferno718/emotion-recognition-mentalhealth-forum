"""
Shared emotion taxonomy for the project.

We collapse GoEmotions' 27 fine-grained labels into 9 categories that are
meaningful in a peer-support-forum context. This keeps the classification
task tractable for classical ML models while staying close to how people
actually express feelings in support threads.

IMPORTANT (ethics): these are *self-reported / text-expressed emotion*
categories, not clinical or diagnostic categories. Nothing here should be
read as a diagnosis of anxiety disorder, depression, etc. — only as
"the text expresses language associated with fear/anxiety", and so on.
"""

EMOTION_LABELS = [
    "sadness",
    "fear_anxiety",
    "anger",
    "joy",
    "gratitude",
    "love_support",
    "hope",
    "surprise",
    "neutral",
]


GOEMOTIONS_TO_SUPPORT = {
    "sadness": "sadness",
    "grief": "sadness",
    "disappointment": "sadness",
    "remorse": "sadness",
    "embarrassment": "sadness",

    "fear": "fear_anxiety",
    "nervousness": "fear_anxiety",

    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "anger",

    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "relief": "joy",
    "pride": "joy",

    "gratitude": "gratitude",

    "love": "love_support",
    "caring": "love_support",
    "admiration": "love_support",

    "optimism": "hope",
    "desire": "hope",
    "approval": "hope",

    "surprise": "surprise",
    "curiosity": "surprise",
    "confusion": "surprise",
    "realization": "surprise",

    "neutral": "neutral",
}

VALENCE = {
    "sadness": -1.0,
    "fear_anxiety": -0.8,
    "anger": -0.7,
    "neutral": 0.0,
    "surprise": 0.1,
    "hope": 0.5,
    "love_support": 0.7,
    "gratitude": 0.8,
    "joy": 1.0,
}

EMOTION_COLORS = {
    "sadness": "#4C6EF5",
    "fear_anxiety": "#7048E8",
    "anger": "#E03131",
    "neutral": "#868E96",
    "surprise": "#F59F00",
    "hope": "#12B886",
    "love_support": "#E64980",
    "gratitude": "#15AABF",
    "joy": "#40C057",
}

DISCLAIMER = (
    "This tool classifies the *emotional language* of forum text using "
    "statistical/ML models trained on general emotion-labeled text. "
    "It does **not** diagnose depression, anxiety disorder, suicidality, "
    "or any other clinical condition, and it is not a substitute for "
    "professional mental health care. Predictions can be wrong — treat "
    "them as a rough, exploratory signal only."
)
