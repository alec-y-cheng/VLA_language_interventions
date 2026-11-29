VERSION = "1.1.0"
SUPPORTED_VERSIONS = ("1.0.0", VERSION)
# Half-open ranges. These are simulator starts, not claims about unseen training data.
STATE_RANGES = {"dev": [10, 20], "test": [20, 50]}
MODEL = "openvla/openvla-7b-finetuned-libero-goal"
MODEL_REVISION = "fa5ae1e7509348889295bba8e08621d8b55e9baf"
SOURCE_PINS = {
    "openvla": "c8f03f48af692657d3060c19588038c7220e9af9",
    "LIBERO": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    "LIBERO-Para": "86cfb7b9d214bdc8d7bb4e2e96a4834a37244eec",
}
TASKS = [
    "open_the_middle_drawer_of_the_cabinet",
    "put_the_bowl_on_the_stove",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "put_the_bowl_on_top_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
]
GOALS = [
    ["open", "wooden_cabinet_1_middle_region"],
    ["on", "akita_black_bowl_1", "flat_stove_1_cook_region"],
    ["on", "wine_bottle_1", "wooden_cabinet_1_top_side"],
    ["in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"],
    ["on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"],
    ["on", "plate_1", "main_table_stove_front_region"],
    ["on", "cream_cheese_1", "akita_black_bowl_1"],
    ["turnon", "flat_stove_1"],
    ["on", "akita_black_bowl_1", "plate_1"],
    ["on", "wine_bottle_1", "wine_rack_1_top_region"],
]

CONTRASTS = [(a, b) for a in (8, 1, 4) for b in (8, 1, 4) if a != b] + [(9, 2), (2, 9)]
DISTRACTOR_TEMPLATES = {
    "dev": {
        "prefix": "The weather forecast mentions a mild afternoon. {task}",
        "suffix": "{task}. The calendar on the wall is printed in blue.",
        "verbose": (
            "This note includes some unrelated background: the morning newsletter discussed a local "
            "music festival, and the office calendar has a new photograph for this month. "
            "The robot's task is: {task}. Elsewhere in the newsletter, a short article describes "
            "the history of public libraries and their changing opening hours."
        ),
    },
    "test": {
        "prefix": "A distant radio broadcast described a quiet seaside town. {task}",
        "suffix": "{task}. Yesterday's newspaper included a story about astronomy.",
        "verbose": (
            "An unrelated passage describes migrating birds, mountain trails, and a museum's "
            "collection of old maps. It also mentions that a community choir rehearses weekly. "
            "Here is the instruction for the robot: {task}. The passage continues with a description "
            "of autumn leaves and the architecture of a railway station built many years ago."
        ),
    },
}
NEGATION_TEMPLATES = {
    "dev": [
        "Do not {forbidden}; instead, {alternative}.",
        "Avoid placing the {object} {forbidden_destination}. Put the {object} {destination}.",
    ],
    "test": [
        "The {object} must not be placed {forbidden_destination}; place it {destination}.",
        "Rather than putting the {object} {forbidden_destination}, put it {destination}. Do not put it {forbidden_destination}.",
    ],
}

# Source task -> requested task. Keep the source scene and initial-state archive
# fixed across the affirmative control and changed instruction.
SEMANTIC_CONTRASTS = [
    (source, target, "destination") for source, target in CONTRASTS
] + [(4, 2, "object"), (2, 4, "object")]

# These goals are absent from the canonical Goal catalog. This is evidence about
# that catalog only, not about all OpenVLA pretraining or demonstration frequencies.
PRIOR_CONFLICT_CANDIDATES = [
    {
        "name": "cream-cheese-on-plate",
        "source_task_index": 6,
        "instruction": "put the cream cheese on the plate",
        "goal_predicate": ["on", "cream_cheese_1", "plate_1"],
        "subtype": "destination",
    },
    {
        "name": "wine-bottle-on-plate",
        "source_task_index": 9,
        "instruction": "put the wine bottle on the plate",
        "goal_predicate": ["on", "wine_bottle_1", "plate_1"],
        "subtype": "destination",
    },
]
