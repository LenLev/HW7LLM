"""Build a minimal black-and-white report from saved, measured results."""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parent
ART = ROOT/'artifacts_compression_hw'
results = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in (ART/'evaluations').glob('*.json')}
notes = json.loads((ROOT/'report_notes.json').read_text(encoding='utf-8'))
summary = json.loads((ART/'distillation_summary.json').read_text())
regular = Path('C:/Windows/Fonts/arial.ttf')
bold = Path('C:/Windows/Fonts/arialbd.ttf')
if not regular.exists():
    regular = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    bold = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
pdfmetrics.registerFont(TTFont('Body', str(regular)))
pdfmetrics.registerFont(TTFont('Bold', str(bold)))
body = ParagraphStyle('body', fontName='Body', fontSize=10, leading=13, spaceAfter=7)
head = ParagraphStyle('head', parent=body, fontName='Bold', fontSize=12, leading=15, spaceBefore=9)
title = ParagraphStyle('title', parent=head, fontSize=16, leading=20, spaceBefore=0)
small = ParagraphStyle('small', parent=body, fontSize=8, leading=10, spaceAfter=0)
story, markdown = [], []
keys = ['quality','intent_accuracy','slot_micro_f1','frame_exact_match','valid_json_rate']

def pct(value):
    return f'{100*value:.2f}'.replace('.', ',')

def p(text, style=body):
    assert not any(c in text for c in '\u2014\u2013\u2192'), text
    story.append(Paragraph(escape(text), style))
    markdown.append(text+'\n')

def table(headers, rows, widths):
    items = [[Paragraph(escape(str(value)), small) for value in row] for row in [headers,*rows]]
    t = Table(items, colWidths=[width*mm for width in widths], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('LINEBELOW',(0,0),(-1,0),.7,colors.black),
                          ('LINEBELOW',(0,1),(-1,-1),.25,colors.black),
                          ('VALIGN',(0,0),(-1,-1),'TOP'),
                          ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.extend([t, Spacer(1,8)])
    markdown.extend(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'])
    markdown.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    markdown.append('')

p('HW7. Квантизация и дистилляция', title)
p('Бейзлайн и ученик: Qwen3-1.7B. Учитель: Qwen3-32B, BF16. Использована одна A100 80 GB, GPU 0. Меньшая модель ученика разрешена условием и позволяет провести полное дообучение.')
p('MASSIVE ru-RU: одинаковые 256 примеров dev, seed=42. Greedy decoding, без thinking, до 128 новых токенов. Калибровка и обучение используют только train. Q = (Intent Accuracy + Slot Micro F1) / 2. JSON проверяется по исходной схеме и допустимым меткам, без исправлений ответа. Метрики качества указаны в %, размер - в GiB.')
p('1. Квантизация', head)
p('Калибровка: 128 блоков по 1024 токена, одинаковый объем для MASSIVE и WikiText. MASSIVE: промпт + gold из train; WikiText: обычный train-текст. Основные веса квантизуются симметрично, embedding и lm_head остаются BF16. SmoothQuant: W8A8, динамические INT8-активации. Оценщик распаковывает веса в BF16, сохраняя ошибки квантизации.')
names = [('baseline','BF16'),('awq_massive','AWQ MASSIVE'),('awq_wikitext','AWQ WikiText'),
         ('gptq_g128','GPTQ g128'),('gptq_g32','GPTQ g32'),('gptq_keep_edges','GPTQ + BF16 блоки'),
         ('smoothquant_05','SmoothQuant 0.5'),('smoothquant_08','SmoothQuant 0.8')]
rows=[]
for key,label in names:
    r=results[key]
    rows.append([label,*[pct(r[k]) for k in keys],f"{r['size_gib']:.2f}"])
table(['Модель','Quality','Intent Accuracy','Slot Micro F1','Frame Exact Match','Valid JSON Rate','GiB'], rows, [48,21,21,21,21,21,21])
p('AWQ и GPTQ: W4A16, group size 128, кроме g32. В GPTQ + BF16 блоки первый и последний Transformer-блок оставлены в исходной точности. Для SmoothQuant меняется только smoothing_strength: 0,5 -> 0,8.')
p(notes['quantization'])
p('Асимметричный AWQ был сохранен, но не оценен: compressed-tensors 0.12.2 не поддерживает распаковку packed zero points в исходном оценщике. Ошибка описана в failed_experiments.json; метрика не заявляется.')
story.append(PageBreak())
p('2. Hard-label дистилляция', head)
p('Учитель генерирует ответы на 1024 случайных примера train, seed=42. Ученик обучается на токенах этих ответов; промпт и padding маскируются значением -100. Gold из MASSIVE не используется как обучающая метка.')
p('Все старты - из одного исходного BF16-чекпоинта, полное SFT. AdamW, 3 эпохи, batch 2, accumulation 8 (effective batch 16), warmup 10%, cosine schedule, weight decay 0,01, gradient checkpointing. Меняются объем данных и learning rate.')
student_keys = sorted((key for key in results if key.startswith('student_')),
                      key=lambda key: (results[key]['samples'], results[key]['learning_rate']))
rows = []
for key in ['baseline','teacher',*student_keys]:
    r=results[key]
    if key.startswith('student_'):
        rate = f"{r['learning_rate']:.0e}".replace('e-0', 'e-')
        label = f"SFT {r['samples']} / {rate}"
    else:
        label = {'baseline': 'Бейзлайн', 'teacher': 'Учитель'}[key]
    rows.append([label,*[pct(r[k]) for k in keys]])
table(['Модель / N / LR','Quality','Intent Accuracy','Slot Micro F1','Frame Exact Match','Valid JSON Rate'], rows, [59,23,23,23,23,23])
p(notes['distillation'])
best = results[summary['best_run']]
rate = f"{best['learning_rate']:.0e}".replace('e-0', 'e-')
p(f"Лучший ученик: N = {best['samples']}, LR = {rate}. Q = {pct(summary['student_quality'])}%, учитель = {pct(summary['teacher_quality'])}%. Отношение Q ученика к Q учителя: {100*summary['fraction_of_teacher']:.2f}%.")
p('Цель 90% качества учителя достигнута.' if summary['reaches_90_percent'] else 'Цель 90% качества учителя не достигнута. Проведенные эксперименты и сравнение с бейзлайном приведены выше.')
p(notes['limitations'])
p('Для сдачи оставлен один INT4-чекпоинт: quantized/gptq_g32, W4A16, symmetric=true, группа 32, MASSIVE train, 128 блоков по 1024 токена. Dev Quality = 18,26%. Также сохранены evaluations, teacher_answers/answers.jsonl и student_sft в artifacts_compression_hw. Проверка метрик: audit_results.py; повтор экспериментов: ноутбук.')
SimpleDocTemplate(str(ROOT/'report.pdf'), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                  topMargin=16*mm, bottomMargin=16*mm, title='HW7. Квантизация и дистилляция').build(story)
(ROOT/'report.md').write_text('\n'.join(markdown), encoding='utf-8', newline='\n')
extra = ['size_gib', 'method', 'calibration', 'bits', 'group_size', 'alpha',
         'samples', 'learning_rate', 'epochs']
all_rows = []
for name, row in results.items():
    config = row.get('configuration', {})
    all_rows.append(dict(run=name, **{k:row[k] for k in keys}, n=row['n'],
                         **{k: row.get(k, config.get(k, '')) for k in extra}))
with (ROOT/'results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]),lineterminator='\n')
    writer.writeheader(); writer.writerows(all_rows)
print(ROOT/'report.pdf')
