DATASETS = ["kuhar", "wesad", "pamap2"]

CHANNELS = {
    "kuhar": {
        "acc": ["acc_x", "acc_y", "acc_z"],
        "gyro": ["gyro_x", "gyro_y", "gyro_z"],
    },
    "wesad": {
        "chest": ["ECG", "EMG", "EDA", "Temp", "Resp", "ACC_x", "ACC_y", "ACC_z"],
        "wrist": ["BVP", "EDA", "TEMP", "ACC_x", "ACC_y", "ACC_z"],
    },
    "pamap2": {
        position: [f"{position}_{sensor}_{axis}" for sensor in ("acc16", "gyro", "mag") for axis in "xyz"]
        for position in ("hand", "chest", "ankle")
    },
}

CLASS_NAMES = {
    "kuhar": [
        "Stand", "Sit", "Talk-sit", "Talk-stand", "Stand-sit", "Lay", "Lay-stand", "Pick", "Jump",
        "Push-up", "Sit-up", "Walk", "Walk-backward", "Walk-circle", "Run", "Stair-up", "Stair-down",
        "Table-tennis",
    ],
    "wesad": ["baseline", "stress", "amusement"],
    "pamap2": [
        "lying", "sitting", "standing", "walking", "running", "cycling", "nordic_walking",
        "ascending_stairs", "descending_stairs", "vacuum_cleaning", "ironing", "rope_jumping",
    ],
}
