"""Launch the three agreed flows and record elapsed job time. No solver runs on import."""
import json, os, subprocess, sys, time
from pathlib import Path

def main():
    base = Path(__file__).resolve().parent
    os.chdir(base)
    settings = json.loads((base / 'settings.json').read_text())
    if not settings['sphere_boundary_approved']:
        print('The configured central-sphere method has not been selected.', flush=True)
        return 2
    job_id = os.environ.get('SLURM_JOB_ID', time.strftime('local_%Y%m%d_%H%M%S'))
    output = base / 'results' / ('job_' + job_id)
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env['SPH_OUTPUT_ROOT'] = str(output)
    started = time.time()
    tick = time.perf_counter()
    status = 1
    try:
        status = subprocess.run(['srun', '--label', '--cpu-bind=cores', '--kill-on-bad-exit=0',
                                 sys.executable, '-u', 'run_case.py'], env=env).returncode
        return status
    finally:
        record = dict(job_id=job_id, geometry=settings['geometry'],
                      elapsed_s=time.perf_counter()-tick, started_unix_s=started,
                      finished_unix_s=time.time(), returncode=status,
                      tasks=3, threads_per_task=24,
                      timing_scope='Elapsed time of the srun command, including compilation and output; excludes queue time')
        record['flows'] = {}
        for flow in settings['flows']:
            timing_file = output / flow['name'] / 'timing.json'
            record['flows'][flow['name']] = json.loads(timing_file.read_text()) if timing_file.exists() else {'status': 'missing worker timing; check Slurm output'}
        record['sum_worker_cpu_s'] = sum(f.get('process_cpu_s',0.0) for f in record['flows'].values())
        record['max_worker_elapsed_s'] = max((f.get('elapsed_s',0.0) for f in record['flows'].values()),default=0.0)
        (output / 'job_timing.json').write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)

if __name__ == '__main__':
    sys.exit(main())
