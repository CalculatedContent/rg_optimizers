"""Continue an original Tiny Shakespeare AdamW endpoint with the frozen CPU update."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
os.environ['SHORT_GPT_DEVICE']='cpu'
BASE=Path(__file__).resolve().parent
ARM={'native':'adamw','modified':'graft'}
START, FINAL, INTERVAL = 20000, 100000, 500


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_parent(args, source, torch):
    blob=args.parent.read_bytes()
    hdr=f'blob {len(blob)}\0'.encode()
    ensure(len(blob)==source['bytes'] and hashlib.sha1(hdr+blob).hexdigest()==source['git_blob_sha'],
           'Parent checkpoint archive differs from the pinned Git blob')
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        ensure(set(archive.namelist())=={'checkpoint_2000.pt','checkpoint_20000.pt'},'Unexpected parent archive contents')
        state=torch.load(io.BytesIO(archive.read('checkpoint_20000.pt')),map_location='cpu',weights_only=False)
    ident=state['identity']
    ensure(ident['seed']==args.seed and ident['arm']==ARM[args.arm] and state['progress']['step']==START,
           'Parent arm, seed or training step differs')
    ensure([m['step'] for m in state['progress']['history']]==list(range(0,START+1,INTERVAL)),'Incomplete parent history')
    ensure(set(state['rng'])=={'torch_rng','train_rng','numpy_rng','python_rng'},'Incomplete parent RNG state')
    opt=state['optimizer']
    if args.arm=='modified':
        ensure(opt['reference_lr_ratio']==400.0 and len(set(opt['matrix_names']))==16,'Incorrect graft scope or rate')
        opt=opt['optimizer']
    ensure(len(opt['state'])==27 and all(int(st['step'])==START and 'exp_avg' in st and 'exp_avg_sq' in st
            for st in opt['state'].values()),'Incomplete Adam moments or wrong moment step')
    return state


def setup(state, args, run):
    model, opt, rng, recipe=run.setup(ARM[args.arm],args.seed)
    model.load_state_dict(state['model'])
    opt.load_state_dict(run.runtime.cpu_tree(state['optimizer']))
    run.base.restore_rng(state['rng'],rng)
    model.train()
    return model,opt,rng,recipe


def verify_one_update(state,args,frozen,data):
    run=frozen.run
    model,opt,rng,recipe=setup(state,args,run)
    step=state['progress']['step']
    before=frozen.snapshot(model,opt,rng)
    expected_metrics=run.previous.update(model,opt,rng,data['train'],step,recipe,frozen.SCHEDULE)
    expected=frozen.snapshot(model,opt,rng)
    # Serialize all parameter, optimizer, and RNG tensors across a real checkpoint boundary.
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'before.pt'
        run.torch.save(before,path)
        loaded=run.torch.load(path,map_location='cpu',weights_only=False)
        model,opt,rng,recipe=setup(loaded,args,run)
        actual=run.previous.update(model,opt,rng,data['train'],step,recipe,frozen.SCHEDULE)
        frozen.assert_equal(expected_metrics,actual,'loss_and_gradient_norm')
        frozen.assert_equal(expected,frozen.snapshot(model,opt,rng),'model_optimizer_rng_after_real_update')
    frozen.assert_equal(before['optimizer'],state['optimizer'],'input_optimizer_unchanged')
    return {'step':step,'verified_next_update':step+1,'bitwise_model_optimizer_rng_equal':True,
            'loss':actual[0],'gradient_norm_before_clip':actual[1]}


def flatten(record, args, frozen):
    _, matrices=frozen.extract_spectrum(record['alpha'])
    ensure(len(matrices)==18 and len({m['matrix'] for m in matrices})==18,'Expected 18 unique fitted matrices')
    rows=[]
    for mat in matrices:
        alpha, count, size, distance=(mat['fit_'+k] for k in ['alpha','num_pl_spikes','num_evals','D'])
        ensure(mat['fit_status']=='success' and 0 < count <= size and math.isfinite(alpha)
               and math.isfinite(distance) and distance>=0,'Invalid matrix fit')
        rows.append(dict(arm=args.arm,seed=args.seed,step=record['step'],layer=mat['matrix'],
                         alpha=alpha,k=int(count),N=int(size),D=distance))
    weights=[(row['k']/row['N'])/(row['D']+.02) for row in rows]
    average=math.fsum(w*m['alpha'] for w,m in zip(weights,rows))/math.fsum(weights)
    result=dict(arm=args.arm,seed=args.seed,step=record['step'],alpha=average)
    for split in ('validation','test'):
        obs=record[split]; ce=obs['loss_nats_per_character']
        ensure(obs['evaluated_targets']==55769 and math.isfinite(ce),'Invalid full-split evaluation')
        result[split+'_loss']=ce
        result[split+'_ppl']=math.exp(ce)
        result[split+'_accuracy_pct']=100*obs['next_character_accuracy']
    result['sampled_train_loss']=record['train_sample_loss']
    return result,rows


def evaluate_archived(history_row, model, data, args, frozen):
    # Keep original fits at the boundary. Re-evaluate both held-out splits on the restored weights.
    from copy import copy
    row=copy(history_row)
    row['validation']=frozen.run.base.full_eval(model,data['validation'])
    row['test']=frozen.run.base.full_eval(model,data['test'])
    ensure(abs(row['validation']['loss_nats_per_character']-history_row['validation_loss'])<=1e-6,
           'Validation CE differs from original current/best checkpoint')
    return flatten(row,args,frozen)


def atomic_csv(path,rows):
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def write_outputs(folder,prog,run):
    atomic_csv(folder/'per_seed.csv',prog['metrics'])
    atomic_csv(folder/'per_matrix.csv',prog['fits'])
    run.base.write_json(folder/'parent_validation_best.json',prog['parent_validation_best'])
    run.base.write_json(folder/'status.json',dict(step=prog['step'],target=FINAL,
                        complete=prog['step']==FINAL,updated_at=utc(),training_seconds=prog['training_seconds'],
                        best_validation_step=prog['best_step'],best_validation_loss=prog['best_loss']))


def train(args):
    root=args.experiments_root.resolve()
    sys.path.insert(0,str(root/'2026-11-28_sgdm_100k'))
    import continue_run as frozen
    run=frozen.run
    packages=frozen.launcher.verify()
    run.torch.set_num_threads(1);run.torch.set_num_interop_threads(1)
    run.runtime.DEVICE='cpu';run.runtime.initialize()
    run.RATIO=400.0
    data=run.base.load_data(frozen.SOURCE/'data/input.txt')
    source=next(r for r in json.loads((BASE/'parent_sources.json').read_text())
                if r['arm']==args.arm and r['seed']==args.seed)
    design=dict(arm=args.arm,seed=args.seed,source=source,
                cpu=run.runtime.environment(),packages=packages,source_sha256=file_sha(Path(__file__)),
                continuation_helper_sha256=file_sha(Path(frozen.__file__)),fixed_target=FINAL,
                start=START,measure_every=INTERVAL,numerical_threads=1,
                schedule=frozen.SCHEDULE,adam=run.ADAM,graft_reference_ratio=400 if args.arm=='modified' else None,
                corpus_sha256=run.base.INPUT_SHA)
    # Software, optimizer, inputs and reference state define identity. Hardware is recorded separately.
    identity={key:design[key] for key in ['arm','seed','source','packages','source_sha256',
                       'continuation_helper_sha256','fixed_target','start','schedule','adam','graft_reference_ratio','corpus_sha256']}
    folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    disk=folder/'checkpoint_latest.pt'
    with run.previous.lock(folder/'run.lock'):
        parent_state=not disk.exists()
        if parent_state:
            state=load_parent(args,source,run.torch)
            run.base.write_json(folder/'design.json',design)
        else:
            state=run.torch.load(disk,map_location='cpu',weights_only=False)
            ensure(state['identity']==identity,'Continuation checkpoint has another configuration')
            if state['progress']['step']>=args.until_step:
                write_outputs(folder,state['progress'],run)
                return
        audit=verify_one_update(state,args,frozen,data)
        run.base.write_json(folder/'checkpoint_audit.json',audit)
        run.base.write_json(folder/f"resume_audit_{state['progress']['step']}.json",audit)
        last_loss=last_norm=None
        if parent_state:
            parent=state['progress']
            best_row=next(r for r in parent['history'] if r['step']==parent['best_step'])
            model,opt,rng,recipe=setup(state,args,run)
            model.load_state_dict(parent['best_state'])
            prev_best,_=evaluate_archived(best_row,model,data,args,frozen)
            model,opt,rng,recipe=setup(state,args,run)
            first,fits=evaluate_archived(parent['history'][-1],model,data,args,frozen)
            ensure(abs(first['test_loss']-source['test_loss'])<=1e-6 and
                   abs(first['test_accuracy_pct']-source['test_accuracy_pct'])<=100.0001/55769,
                   'Boundary test evaluation differs from the archived 20k state')
            prog=dict(step=START,metrics=[first],fits=fits,parent_validation_best=prev_best,
                      best_loss=parent['best_loss'],best_step=parent['best_step'],best_state=parent['best_state'],
                      training_seconds=0.0)
            run.save_checkpoint(disk,model,opt,rng,prog,identity)
            write_outputs(folder,prog,run)
        else:
            model,opt,rng,recipe=setup(state,args,run)
            prog=state['progress']
        ensure(all(group['lr']==.0001 for group in opt.param_groups),'Expected retained native rate floor')
        print(json.dumps(dict(event='resumed',arm=args.arm,seed=args.seed,step=prog['step'],audit=audit)),flush=True)
        while prog['step']<args.until_step:
            start=time.monotonic()
            last_loss,last_norm=run.previous.update(model,opt,rng,data['train'],prog['step'],recipe,frozen.SCHEDULE)
            prog['training_seconds']+=time.monotonic()-start
            prog['step']+=1
            if prog['step']%INTERVAL:
                continue
            record=frozen.examine(model,rng,data,prog['step'])
            row,fits=flatten(record,args,frozen)
            prog['metrics'].append(row);prog['fits'].extend(fits)
            if row['validation_loss']<prog['best_loss']:
                prog.update(best_loss=row['validation_loss'],best_step=prog['step'],
                            best_state=run.runtime.cpu_tree(model.state_dict()))
            run.save_checkpoint(disk,model,opt,rng,prog,identity)
            write_outputs(folder,prog,run)
            print(json.dumps(dict(arm=args.arm,seed=args.seed,step=prog['step'],loss=last_loss,
                                 gradient_norm_before_clip=last_norm,validation_loss=row['validation_loss'],
                                 alpha=row['alpha'],test_ppl=row['test_ppl'])),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiments-root',type=Path,default=BASE.parent)
    cli.add_argument('--arm',choices=ARM,required=True)
    cli.add_argument('--seed',type=int,choices=range(1340,1345),required=True)
    cli.add_argument('--target',type=int,choices=[FINAL],default=FINAL)
    cli.add_argument('--until-step',type=int,default=FINAL)
    cli.add_argument('--parent',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if not START<=args.until_step<=args.target or args.until_step%INTERVAL:
        cli.error('--until-step must be in 20000..100000 on a 500-update boundary')
    train(args)
