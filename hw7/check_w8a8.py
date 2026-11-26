"""Verify that INT8 activation quantization survives checkpoint reloading."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, CompressedTensorsConfig
from quantization import frozen_integer_loading

torch.set_num_threads(2)
path = Path('artifacts_compression_hw/quantized/smoothquant_05')
with frozen_integer_loading():
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map='cpu', torch_dtype=torch.bfloat16,
        quantization_config=CompressedTensorsConfig(run_compressed=False),
    )
checked = []
for name, module in model.named_modules():
    scheme = getattr(module, 'quantization_scheme', None)
    if scheme is None or scheme.input_activations is None:
        continue
    activation = scheme.input_activations
    assert activation.num_bits == 8 and activation.dynamic
    assert str(activation.type) == 'int'
    assert getattr(module.quantization_status, 'value', module.quantization_status) == 'frozen'
    assert getattr(module, 'quantization_enabled', True)
    assert module.weight.dtype == torch.bfloat16
    checked.append(name)
assert len(checked) == 196
result = dict(int8_dynamic_input_modules=len(checked), weights_loaded_as='bfloat16',
              quantization_status='frozen', modules=checked)
Path('artifacts_compression_hw/w8a8_loading_check.json').write_text(json.dumps(result, indent=2))
print({key:value for key,value in result.items() if key != 'modules'})
