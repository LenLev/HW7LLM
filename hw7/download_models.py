import json
from pathlib import Path
from huggingface_hub import snapshot_download

manifest = Path('model_revisions.json')
revisions = json.loads(manifest.read_text()) if manifest.exists() else {}
for model in ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-32B']:
    path = snapshot_download(model, revision=revisions.get(model), allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'merges.txt'])
    revisions[model] = Path(path).name
    print(model, revisions[model], flush=True)
Path('model_revisions.json').write_text(json.dumps(revisions, indent=2))
