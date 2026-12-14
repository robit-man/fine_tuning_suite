"""Requested affect grades for matched human recordings."""

PROTOCOL = "graded-affect-v1"
SPLITS = ("train", "dev")
DIRECTIONS = {
    "anger": "Read with anger or irritation.",
    "happiness": "Read with happiness or enjoyment.",
    "sadness": "Read with sadness or disappointment.",
    "surprise": "Read as though something genuinely caught you by surprise.",
}
STYLES = tuple(DIRECTIONS)
TAKE_GUIDANCE = {
    "neutral": "Read conversationally in your usual voice.",
    "subtle": "Let a little of the requested feeling through.",
    "clear": "Make the requested feeling clear in your voice.",
    "strong": "Express the feeling strongly and keep every word clear.",
}
TAKES = tuple(TAKE_GUIDANCE)
