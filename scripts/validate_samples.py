from pathlib import Path
import json
from ledgerlens.extraction import extract_pdf
out = Path('reports'); out.mkdir(exist_ok=True)
for p in Path('data/samples').glob('*.pdf'):
    result = extract_pdf(p)
    (out / f'{p.stem}.json').write_text(json.dumps(result, indent=2))
    print(p.name, json.dumps({'pages':len(result['pages']), 'rows':len(result['transactions']), 'page_statuses':result['pages'], 'reconciliation':result['reconciliation']}, indent=2))
