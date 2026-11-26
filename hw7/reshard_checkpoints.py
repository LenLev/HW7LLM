"""Split large safetensors for Git LFS without changing model tensors."""
import json
import argparse
from pathlib import Path
import shutil
import torch
from safetensors.torch import load_file
from huggingface_hub import save_torch_state_dict

root = Path('artifacts_compression_hw').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('checkpoints', nargs='*', help='Paths relative to artifacts_compression_hw')
args = parser.parse_args()
torch.set_num_threads(2)
manifest = root / 'reshard_verification.json'
records = json.loads(manifest.read_text()) if manifest.exists() else []
folders = {root / name for name in args.checkpoints} if args.checkpoints else {p.parent for p in root.rglob('*.safetensors')}
for folder in sorted(folders):
    folder = folder.resolve()
    assert root in folder.parents
    files = sorted(folder.glob('*.safetensors'))
    if max(p.stat().st_size for p in files) <= 1_000_000_000:
        continue
    temporary = folder / '_reshard'
    if temporary.exists():
        raise RuntimeError(f'Unexpected existing temporary directory: {temporary}')
    temporary.mkdir()
    tensors = {}
    for file in files:
        part = load_file(file, device='cpu')
        assert not tensors.keys() & part.keys()
        tensors.update(part)
    save_torch_state_dict(tensors, temporary, max_shard_size='1GB', metadata={'format': 'pt'})
    checked = set()
    for file in sorted(temporary.glob('*.safetensors')):
        part = load_file(file, device='cpu')
        for key, tensor in part.items():
            assert key not in checked
            assert tensor.dtype == tensors[key].dtype
            assert torch.equal(tensor, tensors[key]), key
            checked.add(key)
    assert checked == set(tensors)
    for file in files:
        file.unlink()
    index = folder / 'model.safetensors.index.json'
    if index.exists():
        index.unlink()
    for file in temporary.iterdir():
        shutil.move(str(file), folder / file.name)
    temporary.rmdir()
    records.append({'path': str(folder.relative_to(root)), 'tensors_verified': len(checked)})
    del tensors, part
    print(records[-1], flush=True)
manifest.write_text(json.dumps(records, indent=2))
