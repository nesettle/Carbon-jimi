# -*- coding: utf-8 -*-
'''Stage 7d: runs every acceptance check, then writes results/validation_report.md and results/run_manifest.json.
Run from the project root:  python -m src.validation_report config/experiment.yaml
'''
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

from src import data_io
from src import validation_baselines as VB
from src import validation_core as VC
from src import validation_eval as VE
from src import validation_rank as VR

REPAIRS = [
    'Diagnostic printouts during the build used a %.3g format, so pair totals appeared as 9570, 1280 and 2440; the full-precision values (9566, 1285, 2442) agree exactly with the degree identity. This was a display issue, not a calculation error; saved diagnostics are full precision.',
    'Before the evaluation stage the training files, the 48 ranking files and the future-target files were re-hashed and found unchanged.',
    'Apart from the display issue above, no numerical defect had to be repaired during this build (the table above is authoritative).',
]
EXCLUDED = ('Resampling rank stability, bootstrap, rolling windows, ALS / WALS / HeatS / ProbS, three-tier affinity, AP / AUC / Top-k hit rates, '
            'significance tests and performance prediction were deliberately not implemented. On 2026-11-20 the user asked for three '
            'supplementary baselines (paper cosine, binary cosine, pure popularity); they live in results/baselines, are evaluated '
            'on the same four targets, and did not change any main output.')


def run_pytest(root):
    r = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider'], cwd=str(root), capture_output=True, text=True, encoding='utf-8', errors='replace')
    lines = [x for x in r.stdout.splitlines() if ' passed' in x or ' failed' in x or ' error' in x]
    return r.returncode == 0, (lines[-1] if lines else r.stdout[-200:])


def build_manifest(cfg, cfg_path, root, out, pytest_line, t0, rows):
    import openpyxl
    import pytest
    sp = out / 'stage_status.json'
    status = json.load(open(sp, encoding='utf-8')) if sp.exists() else {}
    code = sorted(list((root / 'src').glob('*.py')) + list((root / 'tests').glob('*.py'))) + [root / 'run_integration.py']
    top = sorted(p for p in out.iterdir() if p.is_file() and p.suffix in ('.csv', '.json') and p.name != 'run_manifest.json')
    return {'experiment_id': cfg['experiment_id'], 'started': t0.isoformat(timespec='seconds'), 'finished': datetime.now().isoformat(timespec='seconds'),
            'command': 'python -m src.validation_report ' + cfg_path, 'python': sys.version.split()[0], 'platform': platform.platform(),
            'packages': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'openpyxl': openpyxl.__version__, 'pyyaml': yaml.__version__, 'pytest': pytest.__version__},
            'seeds': {'optimizer_base_seed': cfg['prediction']['optimizer']['base_seed'], 'note': 'optimiser starts are seeded; EB05 root finding uses no random numbers'},
            'input': {'path': cfg['input']['path'], 'sha256': data_io.sha256_file(cfg['input']['path'])},
            'config_sha256': data_io.sha256_file(cfg_path), 'pytest': pytest_line, 'stage_status': status,
            'checks': {'total': len(rows), 'failed': sum(1 for r in rows if not r[1])},
            'sources': {k: {'path': v['path'], 'sha256': data_io.sha256_file(v['path'])} for k, v in cfg['sources'].items()},
            'new_code_sha256': {p.relative_to(root).as_posix(): data_io.sha256_file(p) for p in code},
            'results_sha256': {p.name: data_io.sha256_file(p) for p in top},
            'ranking_manifest_sha256': data_io.sha256_file(out / 'rankings' / 'ranking_manifest.csv')}


def write_report(out, rows, info):
    nf = sum(1 for r in rows if not r[1])
    L = ['# 验收与正确性检查报告', '', '本报告由 src/validation_report.py 生成；每一行都是对已落盘结果的重新核对（含用 scipy 的独立重算）。', '',
         '检查总数 %d，通过 %d，未通过 %d。' % (len(rows), len(rows) - nf, nf), '', '| # | 检查项 | 结果 | 说明 |', '|---|---|---|---|']
    for i, (n, ok, d) in enumerate(rows, 1):
        L.append('| %d | %s | %s | %s |' % (i, n.replace('|', '/'), 'PASS' if ok else 'FAIL', str(d).replace('|', '/')[:220]))
    L += ['', '## 补充信息（不是通过或失败项）', '']
    for k, v in info.items():
        L.append('- %s: %s' % (k, json.dumps(v, ensure_ascii=False)))
    L += ['', '## 失败与修复记录', ''] + ['- ' + r for r in REPAIRS]
    L += ['', '## 本轮刻意不做的内容', '', '- ' + EXCLUDED, '']
    (out / 'validation_report.md').write_text(chr(10).join(L), encoding='utf-8')


def main(cfg_path):
    t0 = datetime.now()
    cfg = data_io.load_config(cfg_path)
    root = Path(cfg['project_root'])
    out = root / 'results'
    rows, info = [], {}
    VC.check_data(cfg, out, rows)
    VC.check_sources(cfg, rows)
    VC.check_background(cfg, out, rows)
    VC.check_fits(cfg, out, rows, info)
    VC.check_quantiles(cfg, out, rows, info)
    VR.check_rankings(cfg, out, rows)
    VR.check_future(cfg, out, rows)
    VE.check_evaluation(cfg, out, rows)
    VB.check_baselines(cfg, out, rows)
    ok_py, line = run_pytest(root)
    VC.add(rows, 'tests: the pytest suite passes', ok_py, line)
    VE.check_independence(cfg, out, rows)
    man = build_manifest(cfg, cfg_path, root, out, line, t0, rows)
    with open(out / 'run_manifest.json', 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    write_report(out, rows, info)
    bad = [r[0] for r in rows if not r[1]]
    for n, ok, d in rows:
        print('PASS' if ok else 'FAIL', '|', n, '|', str(d)[:150])
    print('checks %d, failed %d' % (len(rows), len(bad)))
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1])
