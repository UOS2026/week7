"""Validation-only sweep for AILAB_w7 (DCGAN).

Runs the notebook template for each config but never reaches the FINAL FID EVALUATION cell:
by default it stops before the added analysis cell (STEP 10b); with STOP_AT=final it also runs the
analysis and the pip-install cell and stops right before the FINAL FID cell (smoke tests).
A config is a dict of variable overrides inserted at the '# --- sweep overrides ---' marker of STEP 1.
Configs run in parallel worker processes (one kernel each, sharing the job's GPU).
Usage: python sweep.py <configs.json> [num_parallel]
"""
import copy, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import nbformat
from nbclient import NotebookClient

MARKER = '# --- sweep overrides ---'
STOP = {'analysis': '# STEP 10b (added)', 'final': 'FINAL FID EVALUATION — DO NOT MODIFY'}[os.environ.get('STOP_AT', 'analysis')]


def build(tmpl, name, hp, out_json):
    nb = copy.deepcopy(tmpl)
    cells = []
    for c in nb.cells:
        if c.cell_type == 'code' and (STOP in c.source or 'FINAL FID EVALUATION — DO NOT MODIFY' in c.source):
            break                                   # never reach the final FID evaluation
        if c.cell_type == 'code' and MARKER in c.source:
            c.source = c.source.replace(MARKER, MARKER + '\n' + ''.join(f'{k} = {v!r}\n' for k, v in hp.items()))
        cells.append(c)
    assert not any('_final_fid_evaluated = True' in c.source or 'reference_indices' in c.source for c in cells)
    assert sum(MARKER in c.source for c in cells) == 1
    cells.append(nbformat.v4.new_code_cell(
        'import json\n'
        f'torch.save(model_G.state_dict(), {out_json[:-5] + "_G.pt"!r})\n'
        f'json.dump(dict(name={name!r}, hp={hp!r}, history=history, selected_epoch=selected_epoch, '
        'selected_val_fid=selected_val_fid, best_val_fid=best["val_fid"], best_epoch=best["epoch"], '
        'iter_loss_d=iter_loss_d[::10], iter_loss_g=iter_loss_g[::10], '
        'gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"), '
        f'open({out_json!r}, "w"))'))
    nb.cells = cells
    return nb


def run_one(name, hp):
    out_json = f'results/{name}.json'
    if os.path.exists(out_json):
        return name, 'skipped (exists)'
    nb = build(nbformat.read('template.ipynb', as_version=4), name, hp, out_json)
    t0 = time.time()
    err = None
    try:
        NotebookClient(nb, timeout=int(os.environ.get('CELL_TIMEOUT', 24 * 3600)), kernel_name='python3').execute()
    except Exception as e:
        err = str(e)[-2000:]
    nbformat.write(nb, f'runs/{name}.ipynb')
    if err or not os.path.exists(out_json):
        return name, f'FAILED ({time.time() - t0:.0f}s): {err}'
    r = json.load(open(out_json))
    r['wall_s'] = round(time.time() - t0)
    json.dump(r, open(out_json, 'w'))
    curve = [None if v is None else round(v, 1) for v in r['history']['val_fid']]
    ema = [None if v is None else round(v, 1) for v in r['history']['val_fid_ema']]
    return name, (f'selected val FID {r["selected_val_fid"]:.2f} @ ep {r["selected_epoch"]} '
                  f'(best {r["best_val_fid"]:.2f} @ {r["best_epoch"]}, {r["wall_s"]}s) raw={curve} ema={ema}')


if __name__ == '__main__':
    configs = json.load(open(sys.argv[1]))
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else len(configs)
    os.makedirs('results', exist_ok=True)
    os.makedirs('runs', exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, name, hp) for name, hp in configs.items()]
        for f in as_completed(futs):
            name, msg = f.result()
            print(f'[{name}] {msg}', flush=True)
