"""Small checks for the exercise's padding and loss-mask edge cases."""
import json
import nbformat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from transformers import GenerationConfig
from transformers.generation.utils import GenerationMixin

nb = json.loads(Path('homework_compression_student.ipynb').read_text())
nbformat.validate(nbformat.from_dict(nb))
ns = {}
for index in [4, 15, 18, 33]:
    ns.update(INTENTS=['alarm_set'], SLOT_TYPES=['time'], MAX_NEW_TOKENS=128, MAX_PROMPT_TOKENS=2048)
    exec(''.join(nb['cells'][index]['source']), ns)
trim = ns['trim_answer']
assert trim([4, 2, 0, 0], 2, 0) == [4, 2]
assert trim([4, 0, 0], 2, 0) == [4]
assert trim([4, 2, 2], 2, 2) == [4, 2]
torch = ns['torch']
ns['tokenizer'] = SimpleNamespace(pad_token_id=0, eos_token_id=2)
class FakeModel:
    device = 'cpu'
    generation_config = GenerationConfig(do_sample=True, temperature=0.6, transformers_version='4.55.2')
    def generate(self, input_ids, attention_mask, generation_config, **kwargs):
        legacy, _ = GenerationMixin._prepare_generation_config(self, generation_config, use_model_defaults=True)
        assert legacy.do_sample is True
        effective, _ = GenerationMixin._prepare_generation_config(self, generation_config, **kwargs)
        assert effective.do_sample is False and effective.num_beams == 1
        assert input_ids.tolist() == [[0, 0, 5], [6, 7, 8]]
        assert attention_mask.tolist() == [[0, 0, 1], [1, 1, 1]]
        return torch.cat([input_ids, torch.tensor([[9,2,0],[10,11,2]])], dim=1)
assert ns['generate_answer_ids'](FakeModel(), ns['tokenizer'], [[5],[6,7,8]]) == [[9,2],[10,11,2]]
with tempfile.TemporaryDirectory() as directory:
    Path(directory, 'answers.jsonl').write_text(json.dumps(dict(prompt_ids=[1,5], answer_ids=[7,2]))+'\n')
    dataset = ns['TeacherAnswerDataset'](directory)
    assert dataset[0]['labels'] == [-100,-100,7,2]
    batch = ns['collate_teacher_answers']([dataset[0], dict(input_ids=[1,2], attention_mask=[1,1], labels=[-100,2])])
    assert batch['labels'].tolist() == [[-100,-100,7,2],[-100,2,-100,-100]]
gold = '{"intent":"alarm_set","slots":[["time","семь"]]}'
duplicate = '{"intent":"alarm_set","slots":[["time","семь"],["time","семь"]]}'
metrics = ns['compute_metrics']([duplicate], [gold], ['alarm_set'], ['time'])
assert abs(metrics['slot_micro_f1'] - 2/3) < 1e-9
assert ns['compute_metrics'](['not JSON'], [gold], ['alarm_set'], ['time'])['quality'] == 0
print('Greedy decoding despite Qwen defaults, padding, EOS, loss masks and metrics: OK')
