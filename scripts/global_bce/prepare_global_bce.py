#!/usr/bin/env python3
"""Stage a matched global-score BCE control from the verified full PAM run."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


ORIGINAL_CONFIG_SHA256 = '6f1ec6f00b7100893100cf07d4bef2265b6d5aae8337eefd3f655dd7947fe1c1'
ORIGINAL_SOURCE_SHA256 = 'd34e029ec9d994d74f6cdbfcb53d8383e7ebd86c1396a9a5b94679855c367fe8'
SEEDS = (20261016, 20261017, 20261018)
VARIANT = 'GLOBAL_BCE'
sys.dont_write_bytecode = True


ORIGINAL_LOSS = '''                    scores,_=logits(patch,global_features,text,scale,variant,dot_norm)
                    total,mil,bg=loss(scores,labels,valid,roi,weights,.02 if variant=='MIL_COS_BG' else 0.)'''
CONTROL_LOSS = '''                    scores,global_scores=logits(patch,global_features,text,scale,variant,dot_norm)
                    if variant=='GLOBAL_BCE':
                        from torch.nn.functional import binary_cross_entropy_with_logits
                        terms=binary_cross_entropy_with_logits(global_scores,labels,reduction='none',pos_weight=weights)
                        total=(terms*valid).sum()/valid.sum().clamp(min=1)
                        mil,bg=total,total.new_zeros(())
                    else:
                        total,mil,bg=loss(scores,labels,valid,roi,weights,.02 if variant=='MIL_COS_BG' else 0.)'''
RUNTIME_CHECK = '''        if args.stage=='baseline':baseline(cfg,stop)'''
CONTROL_RUNTIME_CHECK = '''        if all(row['variant']=='GLOBAL_BCE' for row in cfg['tasks']):
            import importlib.metadata
            versions=json.loads((out/'MODEL_PROTOCOL.json').read_text())['versions']
            installed={name:importlib.metadata.version(name) for name in versions}
            mismatches={name:(versions[name],version) for name,version in installed.items()
                        if versions[name]!=version}
            print('Training device:',torch.cuda.get_device_name(),'CUDA:',torch.version.cuda,
                  'cuDNN:',torch.backends.cudnn.version(),'packages:',installed,
                  'historical version differences:',mismatches,flush=True)
        if args.stage=='baseline':baseline(cfg,stop)'''


def read(path):
    return json.loads(path.read_text())


def source_digest(source):
    digest = hashlib.sha256()
    for path in sorted(source.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Expected exactly one source match for {before[:68]!r}')
    return text.replace(before, after, 1)


def derive_source(source, destination):
    destination.mkdir()
    for path in sorted(source.glob('*.py')):
        shutil.copyfile(path, destination / path.name)
    common = destination / 'common.py'
    common_text = replace_once(common.read_text(), "VARIANTS = ['MIL_DOT','MIL_COS','MIL_COS_BG']",
                               "VARIANTS = ['MIL_DOT','MIL_COS','MIL_COS_BG','GLOBAL_BCE']")
    common.write_text(common_text)
    runner = destination / 'runner.py'
    runner_text = replace_once(runner.read_text(), ORIGINAL_LOSS, CONTROL_LOSS)
    runner_text = replace_once(runner_text, RUNTIME_CHECK, CONTROL_RUNTIME_CHECK)
    runner_text = replace_once(runner_text, "    if stop.reason() or stop.remaining()<float(cfg.get('prediction_min_remaining_seconds',1800)):",
                               "    if variant=='GLOBAL_BCE':return\n    if stop.reason() or stop.remaining()<float(cfg.get('prediction_min_remaining_seconds',1800)):")
    runner_text = runner_text.replace('Nonfinite MIL loss', 'Nonfinite training loss')
    runner_text = runner_text.replace('MIL produced no encoder gradient', 'The loss produced no encoder gradient')
    runner.write_text(runner_text)
    for path in (common, runner):
        compile(path.read_text(), str(path), 'exec')
    return source_digest(destination)


def verify_original(original, source):
    if source_digest(source) != ORIGINAL_SOURCE_SHA256:
        raise ValueError('The historical training source digest differs from the archive.')
    sys.path.insert(0, str(source))
    from data import stable_hash, verify_data
    from runner import identity

    cfg = read(original / 'config.json')
    if stable_hash(cfg) != ORIGINAL_CONFIG_SHA256 or Path(cfg['output']).resolve() != original:
        raise ValueError('The configuration is not the original full-run configuration.')
    ready = verify_data(cfg)
    protocol = read(original / 'MODEL_PROTOCOL.json')
    baseline = read(original / 'BASELINE_COMPLETE.json')
    if baseline.get('complete') is not True or baseline.get('identity') != identity(cfg, ready, protocol, 'BASELINE', None):
        raise ValueError('The archived pretrained baseline receipt does not match the original inputs.')
    for seed in SEEDS:
        pam = read(original / f'MIL_COS_seed{seed}' / 'TRAIN_COMPLETE.json')
        if (pam.get('training_complete') is not True or pam.get('epochs') != cfg['epochs']
                or pam.get('training_images') != 237954
                or pam.get('identity') != identity(cfg, ready, protocol, 'MIL_COS', seed)):
            raise ValueError(f'PAM training receipt does not match the verified run for seed {seed}.')
    return cfg, ready, baseline


def stage_control(original, source, output, cfg, ready, baseline):
    from common import write
    from data import stable_hash, verify_data

    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Control output already exists: {output}. Resume with the existing config.')
    with tempfile.TemporaryDirectory(prefix='.global-bce-', dir=output.parent) as scratch:
        stage = Path(scratch) / 'run'
        stage.mkdir(mode=0o700)
        (stage / 'logs').mkdir()
        digest = derive_source(source, stage / 'source')
        control = dict(cfg, output=str(output), source=str(output / 'source'), source_hash=digest,
                       seeds=list(SEEDS), tasks=[dict(variant=VARIANT, seed=seed) for seed in SEEDS],
                       role='Matched weighted global-score BCE control; final evaluation uses the frozen November decoder')
        for name in ('MODEL_PROTOCOL.json', 'DATA_READY.json'):
            shutil.copyfile(original / name, stage / name)
        for relative in ready['files']:
            relative_path = Path(relative)
            if relative_path.is_absolute() or '..' in relative_path.parts:
                raise ValueError(f'Unsafe relative path in the historical data receipt: {relative_path}')
            target = stage / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(original / relative_path)
        verify_data(dict(control, output=str(stage)))
        base_identity = dict(baseline['identity'], config_sha256=stable_hash(control), source_hash=digest)
        write(stage / 'BASELINE_COMPLETE.json', dict(complete=True, identity=base_identity,
              inherited=True, scope='Verified historical initialization and data receipt; no repeated pretrained prediction',
              original_receipt=str(original / 'BASELINE_COMPLETE.json')))
        write(stage / 'config.json', control)
        write(stage / 'CONTROL_PROTOCOL.json', dict(original_output=str(original),
              original_config_sha256=ORIGINAL_CONFIG_SHA256, original_source_sha256=ORIGINAL_SOURCE_SHA256,
              control_config_sha256=stable_hash(control), control_source_sha256=digest,
              data_identity=ready['data_identity'], seeds=list(SEEDS),
              loss='class-weighted BCE on native global positive-minus-negative text margins, with the original label-validity mask',
              loss_history_columns=['weighted_global_bce', 'weighted_global_bce', 'no_background_term'],
              checkpoint_selection='MIMIC val global macro AUROC'))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-output', required=True, type=Path)
    parser.add_argument('--source', type=Path, help='Original source copy, default <original-output>/source')
    parser.add_argument('--output', type=Path, help='New private run directory with an existing parent')
    parser.add_argument('--check', action='store_true', help='Verify inputs without staging the control')
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error('--output is required for staging')
    original = args.original_output.expanduser().resolve(strict=True)
    source = (args.source or original / 'source').expanduser().resolve(strict=True)
    cfg, ready, baseline = verify_original(original, source)
    print(f'Original training configuration, data and PAM receipts verified for {len(SEEDS)} seeds.')
    if not args.check:
        output = args.output.expanduser().absolute()
        if output == original or output.resolve() == original or original in output.resolve().parents:
            parser.error('--output must be outside the original run directory')
        stage_control(original, source, output, cfg, ready, baseline)
        print(f'Control staged at {output}. No GPU job has been submitted.')


if __name__ == '__main__':
    main()
