"""Two distinct sequential model workers, never a retry of either arm.

Qualified one-worker supervisor owns signaling/absolute deadlines/cleanup. The
only extension is an ordered A->B admission contract, after complete owned reap.
Stdlib-only imports, single native parent thread, shared campaign clock.
"""
from tools.foundation_fp32_backward005 import Supervisor


class ModelSupervisor004(Supervisor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_attempts = []
        self.model_completions = []

    def execute_model(self, arm, argv, **kwargs):
        if self.closed or self.first_error or self.owned:
            raise RuntimeError('Prior failure or unsettled owned process')
        order = ('A','B')
        if len(self.model_attempts)>=2 or arm != order[len(self.model_attempts)]:
            raise RuntimeError('Exactly one A then one B; retries forbidden')
        if self.model_completions != self.model_attempts:
            raise RuntimeError('Prior model did not complete')
        self.model_attempts.append(arm)
        self.worker_started = False  # NEW distinct arm, admitted only after owned reap.
        self.log('model_admitted', arm=arm, attempts=list(self.model_attempts))
        result = super().execute(argv, 'model_'+arm, worker=True, **kwargs)
        if self.owned or self.closed or self.first_error:
            raise RuntimeError('Unsettled model completion')
        self.model_completions.append(arm)
        return result
