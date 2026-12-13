"""Windows orchestration recovery; does not modify the frozen training protocol.

Wait for already-running workers before resuming missing groups. Retry atomic
status-file replacement if a concurrent reader briefly denies Windows deletion.
"""
from pathlib import Path
import sys,time,ctypes,json,argparse,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.controlled_campaign import run,OUT
import scripts.controlled_campaign as campaign

def canonical_specs(specifications):
    return json.loads(json.dumps(specifications))

def wait_existing(pids):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handles=[kernel.OpenProcess(0x100000,False,pid) for pid in pids]
    try:
        while any(h and kernel.WaitForSingleObject(h,0)==258 for h in handles):time.sleep(10)
    finally:
        for h in handles:
            if h:kernel.CloseHandle(h)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait-pids',nargs='*',type=int,default=[]);a=parser.parse_args()
    (OUT/'orchestration_recovery.json').write_text(json.dumps({'reason':'Windows status.json replacement denied by concurrent reader; numerical worker processes continued.','waited_pids':a.wait_pids,'training_protocol_unchanged':True,'started_unix':time.time()},indent=2))
    wait_existing(a.wait_pids)
    # JSON stores tuple settings as lists. Compare the same canonical structure
    # on resume without changing any frozen scientific setting or source file.
    original_specs=campaign.specs
    campaign.specs=lambda:canonical_specs(original_specs())
    original=Path.replace
    def replace_retry(self,target):
        for attempt in range(100):
            try:return original(self,target)
            except PermissionError:
                if attempt==99:raise
                time.sleep(.2)
    Path.replace=replace_retry
    if all((OUT/'runs'/j['id']/'completed.json').exists() for j in campaign.specs()):
        campaign.prepare()
        count=0
        for job in campaign.specs():
            record=json.loads((OUT/'runs'/job['id']/'completed.json').read_text())
            assert record['job']['id']==job['id']
            assert {(r['mass'],r['budget']) for r in record['results']}=={tuple(s) for s in job['settings']}
            for result in record['results']:
                assert hashlib.sha256((ROOT/result['checkpoint']).read_bytes()).hexdigest()==result['sha256']
                count+=1
        marker=OUT/'CAMPAIGN_COMPLETE.json'
        if not marker.exists():marker.write_text(json.dumps({'total_groups':50,'completed_groups':50,'checkpoints':count,'active':[],'queued':0,'failed':[],'recovered_completion_marker':True},indent=2))
        print('All',count,'completed checkpoints verified; no training repeated.',flush=True)
    else:run(3)
