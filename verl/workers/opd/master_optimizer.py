"""FP32 master updates for the BF16 OPD actor.

Keep the model and FSDP layout in BF16 so rollout/replay numerical paths stay
unchanged. AdamW updates FP32 master shards and moments, then rounds the model
view once per optimizer step. Offload helpers already move all state tensors.
"""

import torch


class FP32MasterAdamW(torch.optim.AdamW):
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("OPD FP32 master optimizer does not use closures.")
        active = []
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                original_data, original_grad = parameter.data, parameter.grad
                state = self.state[parameter]
                master = state.get("fp32_master")
                if master is None:
                    # Do not populate state yet: AdamW initializes moments only
                    # when its state dictionary is empty.
                    master = original_data.float().clone()
                if master.dtype != torch.float32 or master.shape != original_data.shape:
                    raise ValueError("FP32 master dtype/shape differs from its FSDP shard.")
                if master.device != original_data.device:
                    raise ValueError("Load optimizer state onto the shard device before stepping.")
                active.append((parameter, original_data, original_grad, master))
        try:
            for parameter, _, original_grad, master in active:
                parameter.data = master
                parameter.grad = original_grad.float()
            result = super().step()
            for parameter, original_data, _, master in active:
                self.state[parameter]["fp32_master"] = master
                original_data.copy_(master)
            return result
        finally:
            # Preserve original BF16 storage and gradient views for FSDP.
            for parameter, original_data, original_grad, _ in active:
                parameter.data = original_data
                parameter.grad = original_grad

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        saved_ids = [idx for group in state_dict["param_groups"] for idx in group["params"]]
        parameters = [parameter for group in self.param_groups for parameter in group["params"]]
        # Optimizer.load_state_dict normally casts state to parameter.dtype;
        # here the BF16 model is deliberately not the optimizer master dtype.
        for parameter, saved_id in zip(parameters, saved_ids):
            saved = state_dict["state"].get(saved_id, {})
            for name in ("fp32_master", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in saved:
                    self.state[parameter][name] = saved[name].detach().to(
                        device=parameter.device, dtype=torch.float32
                    ).clone()
