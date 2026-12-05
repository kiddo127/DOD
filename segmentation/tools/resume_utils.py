"""Resume weights/optimizer and continue the LR schedule on an extended budget.

Two mmengine behaviours need correcting when a run is extended:

* ``resume`` restores the scheduler state *including* ``end`` (and the derived
  ``total_iters``), which would pin the schedule to the old banner.  We restore
  everything (scheduler base values included) and then override
  ``begin``/``end``/``total_iters`` from the new config.
* PolyLR is *chainable* (it decays the current lr).  A checkpoint saved at the
  end of the old schedule has lr ~= 0, which would stay 0 forever, so the lr is
  re-seeded with the new schedule's value at the resumed iteration.
* ``IterBasedTrainLoop.run`` replays ``iter`` dataloader steps on startup
  ("Advance dataloader ..."), which costs tens of minutes for long runs.  The
  sampler is an InfiniteSampler, so we skip the replay.
"""
import os
import types


def _skip_dataloader_advance(loop):
    if getattr(loop, '_skip_advance', False):
        return
    loop._skip_advance = True

    def run(self):
        self.runner.call_hook('before_train')
        self.runner.call_hook('before_train_epoch')
        while self._iter < self._max_iters and not self.stop_training:
            self.runner.model.train()
            data_batch = next(self.dataloader_iterator)
            self.run_iter(data_batch)
            self._decide_current_val_interval()
            if (self.runner.val_loop is not None
                    and self._iter >= self.val_begin
                    and self._iter % self.val_interval == 0):
                self.runner.val_loop.run()
        self.runner.call_hook('after_train_epoch')
        self.runner.call_hook('after_train')
        return self.runner.model

    loop.run = types.MethodType(run, loop)


def resume_from_last(runner, work_dir, sched_cfgs=None, skip_advance=True):
    path = os.path.join(work_dir, 'last_checkpoint')
    if not os.path.isfile(path):
        return False
    # mmengine writes a *pointer* file containing the checkpoint path
    with open(path) as f:
        ckpt = f.read().strip()
    if not os.path.isabs(ckpt):
        ckpt = os.path.join(work_dir, ckpt)
    if not os.path.isfile(ckpt):
        ckpt = path
    runner.resume(ckpt, resume_optimizer=True, resume_param_scheduler=True)
    from mmengine.optim import OptimWrapper
    if not isinstance(runner.optim_wrapper, OptimWrapper):
        # some (e.g. best) checkpoints carry no optimizer state
        runner.optim_wrapper = runner.build_optim_wrapper(runner.optim_wrapper)
    it = runner.train_loop._iter

    schs = runner.param_schedulers
    if not isinstance(schs, (list, tuple)):
        schs = [schs]
    # checkpoints do not always carry scheduler state -> materialise them from
    # the config so the counter re-seating and LR seeding take effect
    if any(isinstance(s, dict) for s in schs):
        schs = runner.build_param_scheduler(schs)
        runner.param_schedulers = schs
    if not isinstance(schs, (list, tuple)):
        schs = [schs]
    cfgs = list(sched_cfgs) if sched_cfgs is not None else []
    for i, sch in enumerate(schs):
        if i < len(cfgs):
            entry = cfgs[i]
            if 'begin' in entry:
                sch.begin = int(entry['begin'])
            if 'end' in entry:
                sch.end = int(entry['end'])
            elif sch.__class__.__name__ == 'PolyLR':
                sch.end = int(runner.train_loop.max_iters)
        # derived value used by PolyParamScheduler._get_value
        if hasattr(sch, 'total_iters'):
            sch.total_iters = max(1, sch.end - sch.begin - 1)
        if hasattr(sch, '_global_step'):
            sch._global_step = it
        if hasattr(sch, 'last_step'):
            sch.last_step = max(0, it - int(getattr(sch, 'begin', 0)))

    for sch in schs:
        if sch.__class__.__name__ != 'PolyLR':
            continue
        total = max(int(getattr(sch, 'total_iters', 1)), 1)
        frac = min(1.0, max(0.0, sch.last_step / total))
        power = float(getattr(sch, 'power', 1.0))
        eta = float(getattr(sch, 'eta_min', 0.0))
        groups = list(runner.optim_wrapper.optimizer.param_groups)
        bps = getattr(runner.optim_wrapper, 'base_param_settings', None)
        if isinstance(bps, dict) and 'lr' in bps:
            groups.append(bps)  # logging-only "base settings" group
        cap = os.environ.get('RESUME_LR_CAP')
        cap = float(cap) if cap else None
        for group in groups:
            base = group.get('initial_lr', group['lr'])
            lr = (base - eta) * (1.0 - frac)**power + eta
            if cap is not None:
                lr = min(lr, cap)
            group['lr'] = lr

    # Runner.train() calls model.init_weights() unconditionally; mark the
    # model as already initialized so the resumed weights are not overwritten
    # by the pretrained init_cfg / random heads.
    model = runner.model.module if hasattr(runner.model, 'module') else runner.model
    model._is_init = True

    if skip_advance:
        _skip_dataloader_advance(runner.train_loop)
    return True
