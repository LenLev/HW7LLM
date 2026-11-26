import hashlib
import json
from pathlib import Path


def save_evaluation(name, metrics, predictions, rows, **metadata):
    root = Path('artifacts_compression_hw')
    root.mkdir(exist_ok=True)
    records = [dict(id=row['id'], text=row['text'], gold=row['gold'], prediction=prediction)
               for row, prediction in zip(rows, predictions)]
    assert len(records) == len(rows) == metrics['n']
    target = root/'evaluations'
    target.mkdir(exist_ok=True)
    (target/f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
    result = dict(run=name, decoding='greedy', **metadata, **metrics)
    (target/f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def save_split_ids(train, dev):
    root = Path('artifacts_compression_hw')
    ids = dict(train=list(train['id']), dev=list(dev['id']))
    assert not set(ids['train']) & set(ids['dev'])
    (root/'split_ids.json').write_text(json.dumps(ids, indent=2), encoding='utf-8')
    golds = [json.loads(row['gold']) for row in train]
    schema = dict(intents=sorted({row['intent'] for row in golds}),
                  slot_types=sorted({kind for row in golds for kind, value in row['slots']}))
    (root/'schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding='utf-8')


def checkpoint_size(path):
    return sum(p.stat().st_size for p in Path(path).glob('*.safetensors')) / 1024**3
