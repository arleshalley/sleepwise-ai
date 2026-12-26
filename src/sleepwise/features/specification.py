
# SLEEPWISE AI
# Central feature specification

TARGET = "Low_Sleep_Quality"

GROUP_COLUMN = "Profile_Group"

NUMERICAL_FEATURES = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category"
]

FULL_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

FEATURE_SETS = {

    "full": FULL_FEATURES.copy(),

    "reduced": [
        feature
        for feature in FULL_FEATURES
        if feature not in [
            "Diastolic_BP",
            "Daily Steps"
        ]
    ],

    "no_occupation": [
        feature
        for feature in FULL_FEATURES
        if feature not in [
            "Occupation",
            "Diastolic_BP",
            "Daily Steps"
        ]
    ],

    "no_sleep_stress": [
        feature
        for feature in FULL_FEATURES
        if feature not in [
            "Sleep Duration",
            "Stress Level"
        ]
    ],

    "minimal": [
        "Sleep Duration",
        "Stress Level"
    ]
}

FEATURE_SETS.update({
    "sleep_only": ["Sleep Duration"],
    "stress_only": ["Stress Level"]
})

FORBIDDEN_FEATURES = {
    "Person ID",
    "Quality of Sleep",
    "Sleep Disorder",
    TARGET,
    GROUP_COLUMN
}


def get_feature_set(name="full"):

    if name not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set: {name}. "
            f"Available: {list(FEATURE_SETS)}"
        )

    features = FEATURE_SETS[name].copy()

    forbidden = set(features) & FORBIDDEN_FEATURES

    if forbidden:
        raise ValueError(
            f"Forbidden predictors detected: {forbidden}"
        )

    return features


def get_feature_types(name="full"):

    features = get_feature_set(name)

    numerical = [
        feature for feature in features
        if feature in NUMERICAL_FEATURES
    ]

    categorical = [
        feature for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    return numerical, categorical
