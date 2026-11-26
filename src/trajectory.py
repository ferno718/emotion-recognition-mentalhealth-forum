"""
Functions for analyzing the *emotional trajectory* of a support-forum
thread: how the expressed emotion changes message-by-message.

All of this operates on model *predictions* (text-expressed emotion
labels), not on any clinical assessment of the poster.
"""

import numpy as np
import pandas as pd

from emotion_taxonomy import VALENCE, EMOTION_LABELS


def add_valence(df: pd.DataFrame, emotion_col: str = "predicted_emotion") -> pd.DataFrame:
    """Attach a numeric valence score (-1 .. +1) per message."""
    df = df.copy()
    df["valence"] = df[emotion_col].map(VALENCE).fillna(0.0)
    return df


def rolling_valence(df: pd.DataFrame, window: int = 3) -> pd.Series:
    """Smoothed valence trend (simple moving average) across the thread."""
    return df["valence"].rolling(window=window, min_periods=1, center=False).mean()


def dominant_emotion(df: pd.DataFrame, emotion_col: str = "predicted_emotion") -> str:
    if df.empty:
        return "neutral"
    return df[emotion_col].value_counts().idxmax()


def emotion_distribution(df: pd.DataFrame, emotion_col: str = "predicted_emotion") -> pd.Series:
    counts = df[emotion_col].value_counts()
    return (counts / counts.sum()).reindex(EMOTION_LABELS).fillna(0.0)


def volatility(df: pd.DataFrame) -> float:
    """
    How much the emotional valence swings message-to-message.
    Higher = more volatile / less stable trajectory.
    Computed as the mean absolute change in valence between consecutive
    messages (0 = perfectly flat, up to 2.0 = maximal possible swing).
    """
    if len(df) < 2:
        return 0.0
    diffs = np.abs(np.diff(df["valence"].values))
    return float(np.mean(diffs))


def net_shift(df: pd.DataFrame) -> float:
    """
    Difference between the average valence of the second half vs the
    first half of the thread. Positive = thread trends more positive
    over time; negative = trends more negative.
    """
    if len(df) < 2:
        return 0.0
    mid = len(df) // 2
    first_half = df["valence"].iloc[:max(mid, 1)].mean()
    second_half = df["valence"].iloc[mid:].mean()
    return float(second_half - first_half)


def transition_matrix(df: pd.DataFrame, emotion_col: str = "predicted_emotion") -> pd.DataFrame:
    """
    Counts of emotion[i] -> emotion[i+1] transitions across the thread,
    as a labeled matrix (rows = from, cols = to).
    """
    labels = EMOTION_LABELS
    mat = pd.DataFrame(0, index=labels, columns=labels)
    seq = df[emotion_col].tolist()
    for a, b in zip(seq, seq[1:]):
        if a in labels and b in labels:
            mat.loc[a, b] += 1
    return mat


def summarize_thread(df: pd.DataFrame, emotion_col: str = "predicted_emotion") -> dict:
    """One-stop summary dict for display in the app."""
    df = add_valence(df, emotion_col)
    return {
        "n_messages": len(df),
        "dominant_emotion": dominant_emotion(df, emotion_col),
        "avg_valence": round(float(df["valence"].mean()), 3) if len(df) else 0.0,
        "volatility": round(volatility(df), 3),
        "net_shift": round(net_shift(df), 3),
        "distribution": emotion_distribution(df, emotion_col).round(3).to_dict(),
    }
