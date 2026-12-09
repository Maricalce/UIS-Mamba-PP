from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class UISMechanismHook(Hook):
    """Sample stage-level IGS and HSM statistics without retaining feature maps."""

    def __init__(self, interval=50, stage=3):
        self.interval = interval
        self.stage = stage

    def before_run(self, runner):
        model = getattr(runner.model, 'module', runner.model)
        self.scans = [block.TreeSSM for block in model.backbone.levels[self.stage - 1].blocks]

    def before_train_iter(self, runner):
        self.record = runner.iter == 0 or self.every_n_inner_iters(runner, self.interval)
        for scan in self.scans:
            scan.capture_stats = self.record

    def after_train_iter(self, runner):
        if not self.record:
            return
        rows = [scan.last_mechanism_stats for scan in self.scans]
        metrics = {}
        for key in sorted(set().union(*(row for row in rows))):
            values = [float(row[key]) for row in rows if key in row]
            metrics[f'stage{self.stage}_{key}'] = sum(values) / len(values)
        alpha = [scan.pruning_module.alpha for scan in self.scans if scan.pruning_module is not None]
        active_grads = [p.grad for p in alpha if p.grad is not None]
        if alpha:
            metrics[f'stage{self.stage}_alpha_grad_coverage'] = len(active_grads) / len(alpha)
        if active_grads:
            metrics[f'stage{self.stage}_alpha_grad_abs_mean'] = sum(float(g.abs()) for g in active_grads) / len(active_grads)
        for index, row in enumerate(rows, start=1):
            for key in ('tur', 'ndu'):
                if key in row:
                    metrics[f'stage{self.stage}_block{index}_{key}'] = float(row[key])
        if metrics:
            runner.log_buffer.update(metrics, runner.outputs['num_samples'])
            if runner.iter == 0:
                runner.logger.info('UIS mechanism first step: %s', metrics)
        for scan in self.scans:
            scan.capture_stats = False
            scan.last_mechanism_stats.clear()
