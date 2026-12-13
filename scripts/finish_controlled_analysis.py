"""Resume analysis after both campaigns finish, then benchmark without training."""
from pathlib import Path
import sys,time,subprocess,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/controlled_study_v060'

def stage(script,marker):
    if (OUT/marker).exists():return
    log=OUT/(Path(script).stem+'.log')
    with log.open('a',encoding='utf-8') as f:
        subprocess.run([sys.executable,'-B',str(ROOT/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    while not (OUT/'CAMPAIGN_COMPLETE.json').exists():time.sleep(30)
    stage('scripts/evaluate_controlled_campaign.py','evaluation/COMPLETE.json')
    while not (OUT/'nonseparable/results.json').exists():time.sleep(30)
    stage('scripts/benchmark_controlled_solvers.py','solver_benchmark/COMPLETE.json')
    stage('scripts/plot_controlled_study.py','figures/Fig_13_nonseparable_shear.png')
    (OUT/'ANALYSIS_COMPLETE.json').write_text(json.dumps({'completed':True,'time_unix':time.time()},indent=2))
