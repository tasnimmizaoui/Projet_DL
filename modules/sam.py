import torch

class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.
    
    Instead of minimizing the loss directly, SAM finds weights that lie in 
    a FLAT region of the loss landscape → better generalization → higher sensitivity.
    
    How it works (2 steps per batch):
      Step 1 (first_step):  compute gradient → perturb weights toward sharp region
      Step 2 (second_step): compute gradient again at perturbed point → update original weights
    """

    def __init__(self, params, base_optimizer_class, rho=0.05, **kwargs):
        """
        params:               model parameters
        base_optimizer_class: e.g. torch.optim.Adam or torch.optim.SGD
        rho:                  neighborhood size (how far to perturb). Default 0.05
        kwargs:               passed to the base optimizer (lr, weight_decay, etc.)
        """
        defaults = dict(rho=rho, **kwargs)
        super(SAM, self).__init__(params, defaults)
        
        # The actual optimizer that does the weight update
        self.base_optimizer = base_optimizer_class(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.rho = rho

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Perturb weights: move toward the sharpest direction"""
        grad_norm = self._grad_norm()
        
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Save original weights
                self.state[p]["old_p"] = p.data.clone()
                # Perturb: w = w + rho * grad / ||grad||
                e_w = p.grad * scale
                p.add_(e_w)
        
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Restore original weights and apply the actual update"""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Restore original weights
                p.data = self.state[p]["old_p"]
        
        # Now do the real optimizer step with gradients at perturbed point
        self.base_optimizer.step()
        
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        """Compute the global gradient norm across all parameters"""
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
