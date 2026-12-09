"""Regenerate selected recorded diagnostics with final appendix figure numbers."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'docs/manuscript_page_audit/build_figure_package.py'
labels={5:'D1',6:'D2',14:'D3',15:'D4',18:'D5',21:'D6',22:'D7'}
code=source.read_text(encoding='utf-8').replace("f'Fig. {n}. {title}'","f'Fig. {LABELS.get(n,str(n))}. {title}'")
sys.argv=[str(source),'--output',str(ROOT/'outputs/submission_audit_v050/selected_diagnostics')]
exec(compile(code,str(source),'exec'),{'__file__':str(source),'__name__':'__main__','LABELS':labels})
