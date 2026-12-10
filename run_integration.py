# -*- coding: utf-8 -*-
'''Single entry point of the integration project.

  python run_integration.py --config config/experiment.yaml --stage all
  python run_integration.py --config config/experiment.yaml --stage predict    (audit is separate; fits, scores, 48 rankings)
  python run_integration.py --config config/experiment.yaml --stage evaluate   (future targets and all metrics)
  python run_integration.py --config config/experiment.yaml --stage baselines  (supplementary baselines, added 2026-11-20)

Stages: audit | predict | evaluate | baselines | all (= all four in this order). Run from the project root.
Every stage appends its status and timing to results/stage_status.json.
'''
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import data_io  # noqa: E402


def stage_audit(cfg, cfg_path):
    rec = data_io.load_records(cfg)
    data_io.write_audit(cfg, rec, Path(cfg['project_root']) / 'results')


def stage_predict(cfg, cfg_path):
    from src import rankings, train_scores
    train_scores.run_predict(cfg_path)
    rankings.run_rankings(cfg_path)


def stage_evaluate(cfg, cfg_path):
    from src import future_targets, run_evaluation
    future_targets.run_future(cfg_path)
    run_evaluation.run_evaluate(cfg_path)


def stage_baselines(cfg, cfg_path):
    from src import baselines
    baselines.run_baselines(cfg_path)


STAGE_FUNCS = {'audit': stage_audit, 'predict': stage_predict, 'evaluate': stage_evaluate, 'baselines': stage_baselines}


def main():
    ap = argparse.ArgumentParser(description='HER 7,890-record integration experiment')
    ap.add_argument('--config', default='config/experiment.yaml')
    ap.add_argument('--stage', default='all', choices=['audit', 'predict', 'evaluate', 'baselines', 'all'])
    args = ap.parse_args()
    cfg = data_io.load_config(args.config)
    out = Path(cfg['project_root']) / 'results'
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'stage_status.json'
    status = json.load(open(status_path, encoding='utf-8')) if status_path.exists() else {}
    todo = ['audit', 'predict', 'evaluate', 'baselines'] if args.stage == 'all' else [args.stage]
    for name in todo:
        t0 = time.time()
        rec = {'started': datetime.now().isoformat(timespec='seconds'), 'command': ' '.join(sys.argv)}
        try:
            STAGE_FUNCS[name](cfg, args.config)
            rec['status'] = 'ok'
        except Exception as exc:
            rec['status'] = 'failed: %s: %s' % (type(exc).__name__, exc)
            raise
        finally:
            rec['finished'] = datetime.now().isoformat(timespec='seconds')
            rec['elapsed_seconds'] = round(time.time() - t0, 1)
            status[name] = rec
            with open(status_path, 'w', encoding='utf-8') as f:
                json.dump(status, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
