"""Apply graded native Talker conditioning without changing neutral or unit anchors."""


def apply_strength(condition, strength, curvature=None):
    if curvature is None or strength in (0, 1):
        return condition * strength
    return condition * strength + curvature * (strength * (strength - 1))
