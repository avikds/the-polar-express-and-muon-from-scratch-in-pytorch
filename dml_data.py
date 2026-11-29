"""
Minimal dml_data compatibility module for the Polar Express project.

Expected interface:
    import dml_data
    stories = dml_data.load("tinystories").stories

TinyStories is streamed from Hugging Face, so the full dataset is not
downloaded. The default is the first 3,000 training stories.
"""

from dataclasses import dataclass
from itertools import islice


@dataclass
class StoryDataset:
    """Container matching the .stories interface expected by scaffold.py."""
    stories: list[str]


def load(name="tinystories", n_stories=3000):
    """Stream up to n_stories from the TinyStories training split.

    Install the required dependency with:
        python -m pip install datasets
    """
    normalized_name = str(name).strip().lower().replace("_", "").replace("-", "")
    if normalized_name not in {"tinystories", "roneneldantinystories"}:
        raise ValueError(
            f"Unsupported dataset {name!r}. This module supports 'tinystories'."
        )

    if not isinstance(n_stories, int) or n_stories < 1:
        raise ValueError("n_stories must be a positive integer.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "TinyStories loading requires Hugging Face datasets. Install it with: "
            "python -m pip install datasets"
        ) from exc

    # Streaming reads only the requested initial rows rather than downloading
    # the entire multi-gigabyte dataset.
    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
    )

    stories = []
    for row in islice(dataset, n_stories):
        story = row.get("text")
        if isinstance(story, str) and story.strip():
            stories.append(story)

    if not stories:
        raise RuntimeError(
            "No stories were returned. Check your internet connection and "
            "the Hugging Face dataset availability."
        )

    return StoryDataset(stories=stories)
