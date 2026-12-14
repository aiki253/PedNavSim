"""Episode status objects returned in the env info dict."""


class EpisodeInfo:
    def __str__(self):
        return type(self).__name__


class ReachGoal(EpisodeInfo):
    pass


class Collision(EpisodeInfo):
    pass


class WallCollision(Collision):
    """The robot hit a wall (counted as a collision; named separately in the logs)."""


class Timeout(EpisodeInfo):
    pass


class Danger(EpisodeInfo):
    """Robot intruded into a human's discomfort zone (not terminal)."""

    def __init__(self, min_dist):
        self.min_dist = min_dist


class Nothing(EpisodeInfo):
    def __str__(self):
        return ""
