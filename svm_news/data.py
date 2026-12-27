"""Section 5.1 : jeux de donn├®es Reuters-21578 et 20 Newsgroups."""
import numpy as np

ART_20NG = ["alt.atheism", "talk.religion.misc", "comp.graphics", "sci.space"]
ART_REUTERS = ["earn", "acq", "money-fx", "grain"]
ALL_20NG = ["alt.atheism", "comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware",
            "comp.sys.mac.hardware", "comp.windows.x", "misc.forsale", "rec.autos", "rec.motorcycles",
            "rec.sport.baseball", "rec.sport.hockey", "sci.crypt", "sci.electronics", "sci.med", "sci.space",
            "soc.religion.christian", "talk.politics.guns", "talk.politics.mideast", "talk.politics.misc",
            "talk.religion.misc"]
ALL_REUTERS = ["earn", "acq", "money-fx", "grain", "crude", "trade", "interest", "ship", "wheat", "corn"]
DATASETS = {"20 Newsgroups": (ALL_20NG, ART_20NG), "Reuters-21578": (ALL_REUTERS, ART_REUTERS)}


def _subsample(docs, y, max_per_class, seed):
    rng = np.random.RandomState(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if max_per_class and len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.extend(idx)
    keep = np.sort(np.array(keep))
    return [docs[i] for i in keep], y[keep]


def load_20ng(classes, max_per_class=0, seed=0):
    from sklearn.datasets import fetch_20newsgroups
    d = fetch_20newsgroups(subset="all", categories=list(classes), remove=("headers", "footers", "quotes"))
    y = np.array([d.target_names[i] for i in d.target])
    return _subsample(list(d.data), y, max_per_class, seed)


def load_reuters(classes, max_per_class=0, seed=0):
    """Section 5.1.1 : on garde les documents appartenant ├á exactement une des classes choisies
    (les autres ├®tiquettes, par exemple wheat ou corn, sont ignor├®es : un document 'grain' peut en avoir)."""
    import nltk
    nltk.download("reuters", quiet=True)
    from nltk.corpus import reuters
    docs, y = [], []
    for fid in reuters.fileids():
        hit = [c for c in reuters.categories(fid) if c in classes]
        if len(hit) == 1:
            docs.append(reuters.raw(fid))
            y.append(hit[0])
    return _subsample(docs, np.array(y), max_per_class, seed)


def load(name, classes, max_per_class=0, seed=0):
    return (load_20ng if name == "20 Newsgroups" else load_reuters)(classes, max_per_class, seed)
