"""The author's judgement on each famous dataset, applied by famous.py to give the 'after review' score.

leaks: columns left out. copies: which duplicate findings are accepted ("all" ticked ones, "exact" ones only, or none).
Label findings are never accepted here: there was no independent source to check them against.
"""
REVIEW = {
    "titanic": (["boat", "body"], "all", "Lifeboat and body numbers were recorded after the sinking. The tool missed body."),
    "adult": ([], "all", "Copies match on every column including the census weight, so they are treated as copies."),
    "iris": ([], "exact", "Petal measurements are ordinary features: the tool's leak findings are false alarms. The copies are real."),
    "mushroom": ([], "none", "Odour is a real property. Rows describe hypothetical samples built from species descriptions, so near-identical rows are expected."),
    "breast-cancer-wisconsin-original": (["id"], "all", "Sample number."),
    "breast-cancer-wisconsin-diagnostic": (["id"], "all", "Sample number."),
    "pima-diabetes": ([], "all", ""),
    "heart-disease-cleveland": ([], "none", "One pair of similar patients; no reason to think they are the same person."),
    "heart-disease-comprehensive": ([], "all", "The file joins five sources, two of which share patients."),
    "wine-quality-red": ([], "all", "Identical chemistry always comes with an identical rating, far beyond chance."),
    "wine-quality-white": ([], "all", "Identical chemistry always comes with an identical rating, far beyond chance."),
    "bank-marketing": (["duration"], "all", "Call length is only known once the call is over. The tool missed it and only lists it as a strong column."),
    "german-credit": ([], "none", "Two pairs that differ in the amount borrowed; could be repeat customers, not copies."),
    "spambase": ([], "all", "Repeated messages, a real effect of bulk mail."),
    "covertype": ([], "none", "Similar patches of land, not copies."),
    "bike-sharing-hourly": (["instant", "casual", "registered"], "none", "The target is the sum of casual and registered. Near-identical rows are neighbouring hours, not copies."),
    "credit-default-taiwan": (["ID"], "exact", "Row number."),
    "credit-card-fraud": ([], "exact", "The V columns are anonymised, so nothing can be said against them; V11 is treated as a false alarm."),
    "kdd-cup-99": ([], "all", "Repeated connection records."),
    "student-performance": (["G1", "G2"], "all", "Earlier grades of the same course. Legitimate late in the year, not for early warning."),
    "concrete-strength": ([], "all", ""),
    "abalone": ([], "none", "Two pairs of similar animals."),
    "car-evaluation": ([], "all", ""),
    "diamonds": ([], "all", ""),
}
