"""Matched calibration and seven small, controlled quantization experiments."""
import json
from contextlib import contextmanager
from pathlib import Path
import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
from experiment_utils import save_evaluation, checkpoint_size


@contextmanager
def frozen_integer_loading():
    """Transformers 4.55.2: INT8 parameters cannot require gradients on load.

    Freeze parameters before loading, then use the original decompression path.
    This changes neither the saved tensors nor quantization forward hooks.
    """
    from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer
    original = CompressedTensorsHfQuantizer._process_model_before_weight_loading

    def prepare(self, model, **kwargs):
        original(self, model, **kwargs)
        if self.quantization_config.is_quantization_compressed and not self.run_compressed:
            model.requires_grad_(False)

    CompressedTensorsHfQuantizer._process_model_before_weight_loading = prepare
    try:
        yield
    finally:
        CompressedTensorsHfQuantizer._process_model_before_weight_loading = original

CONFIGS = [
    dict(name='awq_massive', method='awq', calibration='massive', bits=4, group_size=128, symmetric=True, samples=128),
    dict(name='awq_wikitext', method='awq', calibration='wikitext', bits=4, group_size=128, symmetric=True, samples=128),
    dict(name='gptq_g128', method='gptq', calibration='massive', bits=4, group_size=128, symmetric=True, samples=128),
    dict(name='gptq_g32', method='gptq', calibration='massive', bits=4, group_size=32, symmetric=True, samples=128),
    dict(name='gptq_keep_edges', method='gptq', calibration='massive', bits=4, group_size=128, symmetric=True, samples=128, keep_edges=True),
    dict(name='smoothquant_05', method='smoothquant', calibration='massive', bits=8, symmetric=True, samples=128, alpha=.5),
    dict(name='smoothquant_08', method='smoothquant', calibration='massive', bits=8, symmetric=True, samples=128, alpha=.8),
]


def calibration_dataset(kind, samples, tokenizer, train_data, encode_prompt, root, length=1024):
    """Pack train-only tokens: both domains have exactly N * 1024 tokens."""
    target = Path(root)/'calibration'
    target.mkdir(exist_ok=True)
    cache = target/f'{kind}_{samples}_{length}.json'
    if cache.exists():
        saved = json.loads(cache.read_text())
        return Dataset.from_dict({'input_ids': saved['input_ids'], 'attention_mask': [[1]*length]*samples})
    tokens, source_ids = [], []
    if kind == 'massive':
        source = train_data.shuffle(seed=42)
    else:
        source = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train').shuffle(seed=42)
    for index, row in enumerate(source):
        if kind == 'massive':
            ids = encode_prompt(tokenizer, row['text']) + tokenizer.encode(row['gold'], add_special_tokens=False)
            source_ids.append(row['id'])
        else:
            if not row['text'].strip():
                continue
            ids = tokenizer.encode(row['text'], add_special_tokens=False)
            source_ids.append(index)
        tokens.extend(ids + [tokenizer.eos_token_id])
        if len(tokens) >= samples*length:
            break
    assert len(tokens) >= samples*length
    blocks = [tokens[i*length:(i+1)*length] for i in range(samples)]
    cache.write_text(json.dumps(dict(domain=kind, split='train', source_ids=source_ids,
                                    seed=42, samples=samples, length=length, input_ids=blocks)), encoding='utf-8')
    return Dataset.from_dict({'input_ids': blocks, 'attention_mask': [[1]*length]*samples})


def run_quantization(cfg, baseline_path, tokenizer, train, dev, encode_prompt, evaluate_checkpoint, clean_memory, artifacts):
    path = Path(artifacts)/'quantized'/cfg['name']
    metrics_file = Path(artifacts)/'evaluations'/f"{cfg['name']}.json"
    if metrics_file.exists() and (path/'checkpoint_complete.json').exists():
        saved = json.loads(metrics_file.read_text())
        assert saved['configuration'] == cfg
        return saved
    if not (path/'checkpoint_complete.json').exists():
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f'Incomplete checkpoint: {path}')
        path.mkdir(parents=True, exist_ok=True)
        calibration = calibration_dataset(cfg['calibration'], cfg['samples'], tokenizer, train, encode_prompt, artifacts)
        model = AutoModelForCausalLM.from_pretrained(baseline_path, torch_dtype=torch.bfloat16).eval()
        ignore = ['lm_head']
        if cfg.get('keep_edges'):
            last = model.config.num_hidden_layers - 1
            ignore += ['re:model.layers.0\\..*', f're:model.layers.{last}\\..*']
        if cfg['method'] in ('awq', 'gptq'):
            group = dict(targets=['Linear'], weights=dict(num_bits=cfg['bits'], type='int',
                         strategy='group', group_size=cfg['group_size'], symmetric=cfg['symmetric']))
            modifier = AWQModifier if cfg['method'] == 'awq' else GPTQModifier
            recipe = [modifier(config_groups={'group_0': group}, ignore=ignore)]
        else:
            # SmoothQuant rescales activations; W8A8 quantizes weights AND activations.
            recipe = [SmoothQuantModifier(smoothing_strength=cfg['alpha']),
                      QuantizationModifier(targets=['Linear'], scheme='W8A8', ignore=ignore)]
        try:
            oneshot(model=model, dataset=calibration, recipe=recipe,
                    max_seq_length=1024, num_calibration_samples=cfg['samples'],
                    shuffle_calibration_samples=False)
            model.save_pretrained(path, save_compressed=True)
            tokenizer.save_pretrained(path)
            (path/'checkpoint_complete.json').write_text(json.dumps(cfg, indent=2))
        finally:
            del model
            clean_memory()
    with frozen_integer_loading():
        metrics, predictions = evaluate_checkpoint(path, dev)
    return save_evaluation(cfg['name'], metrics, predictions, dev,
                           path=str(path), configuration=cfg, size_gib=checkpoint_size(path))
