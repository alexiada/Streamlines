"""BlueBEAR worker: one pure flow per Slurm process."""
import hashlib, importlib, json, os, sys, time, traceback
from pathlib import Path

def main():
    base = Path(__file__).resolve().parent
    config = json.loads((base / 'settings.json').read_text())
    if not config['sphere_boundary_approved']:
        raise RuntimeError('The configured central-sphere method has not been selected.')
    rank = int(os.environ['SLURM_PROCID'])
    if not 0 <= rank < len(config['flows']):
        raise ValueError('Expected exactly three Slurm tasks, one per flow.')
    flow = config['flows'][rank]
    if int(os.environ['SLURM_CPUS_PER_TASK']) != flow['threads']:
        raise ValueError('Thread allocation differs from the explicit settings.')
    out = Path(os.environ['SPH_OUTPUT_ROOT']) / flow['name']
    out.mkdir(parents=True, exist_ok=False)
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'numba_cache')
    (out / 'numba_cache').mkdir()
    record = dict(flow=flow['name'], geometry=config['geometry'],
                  threads=int(os.environ['SLURM_CPUS_PER_TASK']), status='running',
                  started_unix_s=time.time(), settings=flow,
                  settings_sha256=hashlib.sha256((base/'settings.json').read_bytes()).hexdigest())
    tick = time.perf_counter()
    cpu_tick = time.process_time()
    try:
        solver_path = base / 'sphere_solver.py'
        if not solver_path.is_file():
            raise RuntimeError('Missing central-sphere driver; upload the complete package.')
        record['solver_sha256'] = hashlib.sha256(solver_path.read_bytes()).hexdigest()
        record['outer_solver_sha256'] = hashlib.sha256((base/'outer_solver.py').read_bytes()).hexdigest()
        solver = importlib.import_module('sphere_solver')
        record['solver_report'] = solver.run_to_disk(flow, str(out), config['output'])
        record['status'] = 'completed'
        return 0
    except BaseException:
        record['status'] = 'failed'
        record['exception'] = traceback.format_exc()
        raise
    finally:
        record['elapsed_s'] = time.perf_counter()-tick
        record['process_cpu_s'] = time.process_time()-cpu_tick
        record['finished_unix_s'] = time.time()
        record['timing_scope'] = 'Worker elapsed time including import, compilation, integration and writing'
        (out/'timing.json').write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)

if __name__ == '__main__':
    sys.exit(main())
