"""Dataset lists, fixed before any result was looked at.

Three disjoint groups:
  TUNE    thresholds may be tuned on these
  REPORT  planted-problem results are reported on these; never used for tuning
  FAMOUS  the public datasets examined in the write-up; all are reported
"""

# name: (OpenML data id, task)
TUNE = {
    "banknote": (1462, "classification"),
    "phoneme": (1489, "classification"),
    "blood-transfusion": (1464, "classification"),
    "vehicle": (54, "classification"),
    "segment": (40984, "classification"),
    "qsar-biodeg": (1494, "classification"),
    "tic-tac-toe": (50, "classification"),
    "credit-approval": (29, "classification"),
    "wall-robot": (1497, "classification"),
    "kc1": (1067, "classification"),
    "airfoil": (44957, "regression"),
    "energy-efficiency": (44960, "regression"),
    "cpu-activity": (44978, "regression"),
}

REPORT = {
    "magic-telescope": (1120, "classification"),
    "optdigits": (28, "classification"),
    "pendigits": (32, "classification"),
    "satimage": (182, "classification"),
    "churn": (40701, "classification"),
    "steel-plates": (1504, "classification"),
    "waveform": (60, "classification"),
    "nursery": (26, "classification"),
    "cmc": (23, "classification"),
    "eucalyptus": (188, "classification"),
    "kin8nm": (44980, "regression"),
    "grid-stability": (44973, "regression"),
    "miami-housing": (44983, "regression"),
}

# name: (source, id, target, task). uci = archive.ics.uci.edu, openml = openml.org
FAMOUS = {
    "titanic": ("openml", 40945, "survived", "classification"),
    "adult": ("uci", 2, "income", "classification"),
    "iris": ("uci", 53, "class", "classification"),
    "mushroom": ("uci", 73, "class", "classification"),
    "breast-cancer-wisconsin-original": ("uci", 15, "class", "classification"),
    "breast-cancer-wisconsin-diagnostic": ("uci", 17, "diagnosis", "classification"),
    "pima-diabetes": ("openml", 37, "class", "classification"),
    "heart-disease-cleveland": ("uci", 45, "num", "classification"),
    "heart-disease-comprehensive": ("openml", 43672, "target", "classification"),
    "wine-quality-red": ("uci", 186, "quality", "regression"),
    "wine-quality-white": ("uci", 186, "quality", "regression"),
    "bank-marketing": ("uci", 222, "y", "classification"),
    "german-credit": ("uci", 144, "class", "classification"),
    "spambase": ("uci", 94, "class", "classification"),
    "covertype": ("uci", 31, "cover_type", "classification"),
    "bike-sharing-hourly": ("uci", 275, "cnt", "regression"),
    "credit-default-taiwan": ("uci", 350, "default", "classification"),
    "credit-card-fraud": ("openml", 1597, "Class", "classification"),
    "kdd-cup-99": ("uci", 130, "label", "classification"),
    "student-performance": ("uci", 320, "G3", "regression"),
    "concrete-strength": ("uci", 165, "strength", "regression"),
    "abalone": ("uci", 1, "rings", "regression"),
    "car-evaluation": ("uci", 19, "class", "classification"),
    "diamonds": ("openml", 42225, "price", "regression"),
}
