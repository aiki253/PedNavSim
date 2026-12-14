from crowdnav.envs.scenarios.circle_crossing import CircleCrossingScenario
from crowdnav.envs.scenarios.crossing import CrossingScenario
from crowdnav.envs.scenarios.dataset_playback import DatasetPlaybackScenario
from crowdnav.envs.scenarios.dense_playback import DensePlaybackScenario
from crowdnav.envs.scenarios.passing import PassingScenario

# config name (sim.scenario) -> scenario class. Add new scenarios here.
# Scenario classes are constructed via their build(config) classmethod.
SCENARIOS = {
    "circle_crossing": CircleCrossingScenario,
    "dataset_playback": DatasetPlaybackScenario,
    "dense_playback": DensePlaybackScenario,
    "passing": PassingScenario,
    "crossing": CrossingScenario,
}
