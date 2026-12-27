import time
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=600)
at.run()
print("20NG hors ligne -> erreur g?r?e :", [e.value[:60] for e in at.error])
at.sidebar.selectbox[0].set_value("Reuters-21578").run()
print("exceptions chargement :", [e.value for e in at.exception], "| onglets :", len(at.tabs))
def click(label):
    b = [b for b in at.button if b.label.startswith(label)]
    assert b, f"bouton absent : {label} (pr?sents : {[x.label for x in at.button]})"
    t = time.time(); b[0].click().run()
    print(f"{label[:28]:<30} exceptions={[e.value for e in at.exception]} ({time.time()-t:.1f}s)")
click("Lancer la validation crois?e")
print("tableaux apr?s CV :", len(at.dataframe))
click("Tracer")
click("Balayer")
click("Entra?ner")
click("Classer")
print("tableaux finaux :", len(at.dataframe), "| avertissements :", [w.value[:50] for w in at.warning])
