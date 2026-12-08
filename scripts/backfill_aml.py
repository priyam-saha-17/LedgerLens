"""Score existing uploads using the approved India-scope inference adapter."""
from ledgerlens import store
from ledgerlens.aml import score

store.init()
with store.connect() as c:ids=[r['id'] for r in c.execute('SELECT id FROM statements')]
for sid in ids:
    d=store.load(sid);assessments=score(d['transactions'],d['account']);store.save_aml(sid,assessments)
    print(f'{d["filename"]}: scored {len(assessments)} transactions; {sum(a["flagged"] for a in assessments)} model alerts')
