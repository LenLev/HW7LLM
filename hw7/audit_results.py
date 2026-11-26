"""Recompute every reported metric without a GPU, using the instructor's code."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent
ART = ROOT/'artifacts_compression_hw'
names = {'normalize_value','parse_answer','slot_counter','compute_metrics'}

def metric_definitions(path):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    tree = ast.parse(''.join(notebook['cells'][18]['source']))
    return ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])

original = metric_definitions(ROOT/'original/homework_compression_student.ipynb')
filled = metric_definitions(ROOT/'homework_compression_student.ipynb')
assert ast.dump(original) == ast.dump(filled), 'Original metrics were changed'
namespace = dict(json=json, Counter=Counter, Any=Any, Sequence=Sequence)
exec(compile(filled, '<instructor metrics>', 'exec'), namespace)
compute = namespace['compute_metrics']
schema = json.loads((ART/'schema.json').read_text(encoding='utf-8'))
split_ids = json.loads((ART/'split_ids.json').read_text())
assert not set(split_ids['train']) & set(split_ids['dev'])
for domain in ['massive', 'wikitext']:
    calibration = json.loads((ART/'calibration'/f'{domain}_128_1024.json').read_text())
    assert calibration['split'] == 'train'
    assert len(calibration['input_ids']) == 128
    assert all(len(block) == 1024 for block in calibration['input_ids'])
    if domain == 'massive':
        assert set(calibration['source_ids']) <= set(split_ids['train'])
w8a8 = json.loads((ART/'w8a8_loading_check.json').read_text())
assert w8a8['int8_dynamic_input_modules'] == 196
assert w8a8['quantization_status'] == 'frozen'
audited = []
for path in sorted((ART/'evaluations').glob('*.json')):
    metrics = json.loads(path.read_text(encoding='utf-8'))
    assert metrics['decoding'] == 'greedy'
    records = [json.loads(line) for line in path.with_suffix('.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['id'] for row in records] == split_ids['dev']
    recalculated = compute([row['prediction'] for row in records], [row['gold'] for row in records],
                          schema['intents'], schema['slot_types'])
    for key, value in recalculated.items():
        assert abs(metrics[key]-value) < 1e-12, (path, key)
    audited.append(metrics['run'])
answers = [json.loads(line) for line in (ART/'teacher_answers/answers.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(answers) == 1024
assert len({row['id'] for row in answers}) == len(answers)
assert {row['id'] for row in answers} <= set(split_ids['train'])
assert all(row['prompt_ids'] and row['answer_ids'] for row in answers)
quantized = []
for path in (ART/'quantized').glob('*/checkpoint_complete.json'):
    config = json.loads(path.read_text())
    if path.parent.name == 'awq_asym_unsupported':
        continue
    assert (path.parent/'config.json').exists()
    assert any(path.parent.glob('*.safetensors'))
    assert config == json.loads((ART/'evaluations'/f'{path.parent.name}.json').read_text())['configuration']
    quantized.append(path.parent.name)
assert 'gptq_g32' in quantized
assert (ART/'student_sft/config.json').exists()
assert any((ART/'student_sft').glob('*.safetensors'))
summary = json.loads((ART/'distillation_summary.json').read_text())
assert summary['beats_baseline']
best = json.loads((ART/'evaluations'/f"{summary['best_run']}.json").read_text())
final = ART/'student_sft'
selected = ROOT / best['path']
if selected.exists():
    import filecmp
    assert {p.name for p in selected.iterdir()} == {p.name for p in final.iterdir()}
    assert all(filecmp.cmp(p, final/p.name, shallow=False) for p in selected.iterdir())
else:
    manifest = json.loads((ART/'student_manifest.json').read_text())
    assert manifest['best_run'] == summary['best_run']
    assert {p.name for p in final.iterdir()} == set(manifest['files'])
    for name, expected in manifest['files'].items():
        digest = hashlib.sha256()
        with (final/name).open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
        assert digest.hexdigest() == expected, name
result = dict(original_notebook_sha256=hashlib.sha256((ROOT/'original/homework_compression_student.ipynb').read_bytes()).hexdigest(),
              instructor_metrics_unchanged=True, audited_runs=audited, quantized_checkpoints=quantized,
              dev_samples=len(split_ids['dev']), teacher_train_samples=len(answers), no_split_leakage=True,
              matched_calibration_tokens=128*1024, w8a8_dynamic_inputs_verified=True,
              student_matches_selected_checkpoint=True,
              **summary)
(ROOT/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
