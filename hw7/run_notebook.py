"""Execute the submitted notebook in restartable stages; preserve real outputs."""
import argparse
import json
from pathlib import Path
import traceback
import sys
import nbformat
from IPython.utils.capture import capture_output

parser = argparse.ArgumentParser()
parser.add_argument('--stage', choices=['baseline', 'quantization', 'teacher', 'student'], required=True)
args = parser.parse_args()
path = Path('homework_compression_student.ipynb')
notebook = nbformat.read(path, as_version=4)
namespace = {'__name__': '__main__'}
logs = Path('logs')
logs.mkdir(exist_ok=True)

class Tee:
    def __init__(self, captured, live):
        self.captured, self.live = captured, live

    def write(self, text):
        self.live.write(text)
        self.live.flush()
        return self.captured.write(text)

    def flush(self):
        self.captured.flush()
        self.live.flush()

    def __getattr__(self, name):
        return getattr(self.captured, name)

def run(index):
    print(f'START {args.stage} cell {index}', flush=True)
    (logs/'status.json').write_text(json.dumps(dict(stage=args.stage, cell=index, state='running')))
    cell = notebook.cells[index]
    error = None
    with (logs/f'{args.stage}-live.log').open('a', encoding='utf-8') as live, capture_output() as captured:
        live.write(f'\nSTART cell {index}\n')
        saved_stdout, saved_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(saved_stdout, live), Tee(saved_stderr, live)
        try:
            exec(compile(cell.source, f'{path}:cell{index}', 'exec'), namespace)
        except Exception as exc:
            error = exc
            traceback.print_exc()
        finally:
            sys.stdout, sys.stderr = saved_stdout, saved_stderr
    cell.outputs = []
    for stream, output in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
        if output:
            (logs/f'{args.stage}-cell{index}-{stream}.txt').write_text(output, encoding='utf-8')
            cell.outputs.append(nbformat.v4.new_output('stream', name=stream, text=output[-24000:]))
            print(output[-6000:], flush=True)
    for output in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data', data=output.data, metadata=output.metadata))
    cell.execution_count = index+1
    nbformat.write(notebook, path)
    if error:
        (logs/'status.json').write_text(json.dumps(dict(stage=args.stage, cell=index, state='failed', error=repr(error))))
        raise error
    print(f'DONE {args.stage} cell {index}', flush=True)

for index in [4, 5, 7, 8, 10, 11, 12, 14, 15, 18]:
    run(index)
if args.stage == 'baseline':
    baseline = namespace['ARTIFACTS']/'baseline'
    if (baseline/'config.json').exists():
        namespace['BASELINE_PATH'] = baseline
        namespace['tokenizer'] = namespace['AutoTokenizer'].from_pretrained(baseline)
        namespace['baseline_model'] = namespace['AutoModelForCausalLM'].from_pretrained(
            baseline, torch_dtype=namespace['torch'].bfloat16, device_map=namespace['DEVICE'])
    else:
        run(16)
    run(20)
else:
    namespace['BASELINE_PATH'] = namespace['ARTIFACTS']/'baseline'
    namespace['tokenizer'] = namespace['AutoTokenizer'].from_pretrained(namespace['BASELINE_PATH'])
    namespace['baseline_metrics'] = json.loads((namespace['ARTIFACTS']/'baseline_dev.json').read_text())
    if args.stage == 'quantization':
        run(22)
    elif args.stage == 'teacher':
        for index in [26, 27, 28, 30, 31]:
            run(index)
    else:
        run(26)
        namespace['TEACHER_ANSWERS'] = namespace['ARTIFACTS']/'teacher_answers'
        namespace['teacher_metrics'] = json.loads((namespace['ARTIFACTS']/'teacher_dev.json').read_text())
        for index in [33, 34, 35, 37]:
            run(index)
(logs/f'{args.stage}.complete').write_text('complete\n')
(logs/'status.json').write_text(json.dumps(dict(stage=args.stage, state='complete')))
