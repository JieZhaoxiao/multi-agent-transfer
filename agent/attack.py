"""MDCS-OPS with paired OPS measurements and fixed/adaptive gamma arms."""
from contextlib import contextmanager
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .mdcsops import MDCSOPS


INITIAL = dict(Np=20, Ne=10, epsilon_255=16, mdcs_gamma=1.8, rho=0.9)


@contextmanager
def preserve_random_state():
    """Keep diagnostic forward passes out of the future attack RNG stream."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def texture_map(clean):
    """Fixed clean-image 3x3 population standard deviation, normalized per image."""
    gray = (clean * clean.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    patches = F.unfold(F.pad(gray, (1, 1, 1, 1), mode="reflect"), 3)
    std = patches.std(dim=1, unbiased=False).reshape(clean.shape[0], 1, *clean.shape[-2:])
    maximum = std.flatten(1).amax(1).view(-1, 1, 1, 1)
    return torch.where(maximum > 0, std / maximum.clamp_min(1e-30), torch.zeros_like(std))


def quality_projection(clean, candidate, tau, epsilon, rho):
    budget = epsilon * (rho + (1.0 - rho) * tau)
    delta = torch.maximum(torch.minimum(candidate, budget), -budget)
    return (clean + delta).clamp(0, 1), budget


def feasible_png(clean, adversarial, budget):
    """Nearest uint8 image inside the same budget; no extra control parameter.

    Clean images are uint8 inputs. Ordinary PNG rounding could exceed a fractional
    epsilon by half a pixel, so intersect the budget with the uint8 lattice.
    """
    clean_int = (clean * 255).round()
    radius = (budget * 255 + 1e-6).floor()
    values = (adversarial * 255).round()
    values = torch.maximum(torch.minimum(values, clean_int + radius), clean_int - radius)
    return values.clamp(0, 255) / 255


def flat_perturbation(delta, tau):
    weights = (1 - tau).expand_as(delta)
    denominator = weights.sum()
    return None if denominator.item() == 0 else (255 * (weights * delta.abs()).sum() / denominator).item()


def source_statistics(logits, labels, eligible):
    wrong = logits.argmax(1).ne(labels)
    eligible_count = int(eligible.sum())
    true = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.clone().scatter(1, labels[:, None], -torch.inf).amax(1)
    return {
        "asr": 100 * wrong[eligible].float().mean().item() if eligible_count else None,
        "asr_all": 100 * wrong.float().mean().item(),
        "margin": (other[eligible] - true[eligible]).mean().item() if eligible_count else None,
    }


@torch.no_grad()
def gamma_diagnostics(momentum, d_old, d_actual):
    """Local completed-update coefficient sensitivity, without image trials.

    All fractions average over every batch/channel/pixel coordinate. Endpoint
    comparisons hold the executed momentum and the previous coefficients fixed;
    they do not simulate an alternative attack trajectory or its ASR.
    """
    denominator = momentum.detach().abs() + 1e-30
    previous = d_old.detach()
    actual = d_actual.detach()
    d_low = torch.minimum(previous, 1.2 / denominator)
    d_high = torch.minimum(previous, 2.4 / denominator)
    d_fixed = torch.minimum(previous, 1.8 / denominator)
    return {
        "gamma_active_fraction": (actual < previous).float().mean().item(),
        "gamma_sensitive_fraction": (d_low < d_high).float().mean().item(),
        "gamma_effect_vs_fixed_fraction": (actual != d_fixed).float().mean().item(),
    }


class TriAgentMDCSOPS(MDCSOPS):
    def __init__(self, controller, trace_callback=None, monitor=None,
                 max_rounds=10, model_name="resnet50"):
        if max_rounds != 10:
            raise ValueError("This protocol fixes the maximum number of rounds at 10")
        super().__init__(model_name=model_name, epsilon=16 / 255, epoch=10,
                         num_sample_neighbor=10, num_sample_operator=20,
                         decay=1.0, beta=2.0, mdcs_gamma=1.8)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.controller, self.trace_callback, self.monitor = controller, trace_callback, monitor
        self.gamma_mode = controller.gamma_mode
        self.max_rounds = max_rounds

    def emit(self, event):
        if self.trace_callback:
            self.trace_callback(event)

    def get_averaged_gradient(self, data, delta, label, **kwargs):
        """Author's operation order and gradient math, with view references saved."""
        self._quality_views = []
        averaged_gradient = self.get_surrogate_gradient(data, delta, label)
        if not self.using_sampling:
            return averaged_gradient

        selected_eps = random.sample(self.eps_list, min(self.num_sample_neighbor, self.eps_num))
        for eps in selected_eps:
            x_near = data + delta + eps

            self.init_op_list()
            selected_ops = random.sample(self.op_list, min(self.num_sample_operator, self.op_num))
            for op in selected_ops:
                self._quality_views.append((eps, op))
                logits = self.get_logits(op(x_near))
                loss = self.get_loss(logits, label)
                grad = self.get_grad(loss, delta)
                averaged_gradient += grad

        return averaged_gradient / (self.num_sample_neighbor * self.num_sample_operator + 1)

    def get_ops_quality_feedback(self, clean, candidate_delta, projected_delta, labels):
        """Measure paired CE using this round's sampled neighbors and operators.

        Concatenation makes each stochastic operator apply one geometric draw to
        both halves. Its fresh draws are restored afterward, so the measurements
        cannot change future attack sampling. No gradient is requested here.
        """
        started = time.monotonic()
        views = self._quality_views
        batch_size = clean.shape[0]
        with preserve_random_state(), torch.no_grad():
            pair = torch.cat((clean + candidate_delta, clean + projected_delta), dim=0)
            paired_labels = labels.repeat(2)
            accumulated = clean.new_zeros(2)

            def measure(images):
                logits = self.get_logits(images)
                losses = F.cross_entropy(logits, paired_labels, reduction="none")
                return losses.reshape(2, batch_size).mean(dim=1)

            # The untransformed gradient is also one term in the OPS mean.
            accumulated += measure(pair)
            for eps, op in views:
                accumulated += measure(op(pair + eps))
            means = accumulated / (len(views) + 1)
            if not torch.isfinite(means).all():
                raise RuntimeError("Nonfinite paired OPS quality loss")
            before, after = means.cpu().tolist()
        feedback = dict(ops_loss_before=before, ops_loss_after=after,
                        quality_ops_loss=before - after)
        accounting = dict(
            # Two B-image forwards are evaluated in one 2B-image model call.
            quality_source_forward_evaluations=2 * (len(views) + 1),
            quality_model_calls=len(views) + 1,
            quality_diagnostic_seconds=time.monotonic() - started)
        return feedback, accounting

    def set_action(self, action, delta):
        # Strict validation, never change a valid LLM recommendation with a rule.
        expected = {"Np", "Ne", "epsilon_255", "mdcs_gamma", "rho"}
        if set(action) != expected:
            raise ValueError("Incorrect action fields")
        for field in ("Np", "Ne"):
            if isinstance(action[field], bool) or int(action[field]) != action[field] or not 5 <= action[field] <= 30:
                raise ValueError("Invalid sampling count: " + field)
        for field, lower, upper in (("epsilon_255", 1, 16), ("mdcs_gamma", 1.2, 2.4), ("rho", 0, 1)):
            if not np.isfinite(action[field]) or not lower <= action[field] <= upper:
                raise ValueError("Invalid action: " + field)
        if self.controller.gamma_mode == "fixed" and action["mdcs_gamma"] != 1.8:
            raise ValueError("Fixed-gamma arm cannot execute mdcs_gamma other than 1.8")
        rebuild = self.epsilon != action["epsilon_255"] / 255 or self.num_sample_neighbor != action["Ne"] or not self.eps_list
        self.epsilon = action["epsilon_255"] / 255
        self.alpha = self.epsilon / 10
        self.mdcs_gamma = action["mdcs_gamma"]
        self.num_sample_operator = int(action["Np"])
        self.num_sample_neighbor = int(action["Ne"])
        self.num_extra_eps = self.num_sample_neighbor
        self.sample_radius = 2.0 * self.epsilon * (np.arange(0.0, 1.5, 0.25) + 0.25)
        if rebuild:
            self.init_eps_list(delta)

    def run_batch(self, images, labels, batch_info):
        clean = images.detach().to(self.device)
        labels = labels.detach().to(self.device)
        tau = texture_map(clean)
        with torch.no_grad():
            clean_logits = self.model(clean)
            eligible = clean_logits.argmax(1).eq(labels)
            initial_stats = source_statistics(clean_logits, labels, eligible)
        feedback = dict(source_asr_before=initial_stats["asr"], source_asr_after=initial_stats["asr"],
                        source_margin_before=initial_stats["margin"], source_margin_after=initial_stats["margin"],
                        flat_before=0.0, flat_after=0.0, quality_asr_loss=0.0, quality_margin_loss=0.0,
                        ops_loss_before=None, ops_loss_after=None, quality_ops_loss=None,
                        gamma_active_fraction=None, gamma_sensitive_fraction=None)
        action = self.controller.initial_action.copy()
        delta = torch.zeros_like(clean)
        momentum = torch.zeros_like(clean)
        d_t = torch.ones_like(clean)
        self.eps_list = []
        self._quality_views = []
        history, records = [], []
        for round_index in range(1, self.max_rounds + 1):
            started = time.monotonic()
            info = dict(batch_info, completed_rounds=round_index - 1)
            state_before = feedback.copy()
            self.emit(dict(event="decision_start", round=round_index, **info))
            decisions = []
            if round_index > 1:
                # All role calls finish before this round's ONLY MDCS update.
                action, decisions = self.controller.decide(action.copy(), feedback.copy(), history, info)
            self.set_action(action, delta)
            self.emit(dict(event="action_ready", round=round_index, action=action.copy(),
                           initial=(round_index == 1), decisions=decisions, **info))
            delta = delta.detach().requires_grad_(True)
            gradient = self.get_averaged_gradient(clean, delta, labels)
            if not torch.isfinite(gradient).all() or (gradient.abs().mean((1, 2, 3)) == 0).any():
                raise RuntimeError("Nonfinite or zero OPS gradient; aborting instead of changing the method")
            momentum = self.get_momentum(gradient, momentum).detach()
            d_old = d_t.detach()
            d_t = self.get_dt(momentum, d_old).detach()
            gamma_feedback = gamma_diagnostics(momentum, d_old, d_t)
            with torch.no_grad():
                candidate_delta = self.update_delta_nosign(delta, clean, momentum, self.alpha, d_t).detach()
                before = source_statistics(self.model(clean + candidate_delta), labels, eligible)
                projected, budget = quality_projection(clean, candidate_delta, tau, self.epsilon, action["rho"])
                # Preserve the author's continuous iteration state. Quantize a
                # copy for target stopping and final export, never each update.
                adversarial = projected
                delta = (adversarial - clean).detach()
                after = source_statistics(self.model(adversarial), labels, eligible)
                exported = feasible_png(clean, adversarial, budget)
                ops_feedback, ops_accounting = self.get_ops_quality_feedback(clean, candidate_delta, delta, labels)
                feedback = dict(source_asr_before=before["asr"], source_asr_after=after["asr"],
                                source_margin_before=before["margin"], source_margin_after=after["margin"],
                                quality_margin_loss=(before["margin"] - after["margin"]) if before["margin"] is not None and after["margin"] is not None else None,
                                flat_before=flat_perturbation(candidate_delta, tau),
                                flat_after=flat_perturbation(delta, tau),
                                quality_asr_loss=(before["asr"] - after["asr"]) if after["asr"] is not None else None)
                feedback.update(ops_feedback)
                feedback.update({k: gamma_feedback[k] for k in (
                    "gamma_active_fraction", "gamma_sensitive_fraction")})
                # No monitor/target values are included in controller history.
                memory = dict(round=round_index, state_before=state_before,
                              action=action.copy(), feedback=feedback.copy())
                history.append(memory)
                target_asr = self.monitor(exported, labels) if self.monitor else {}
                average = float(np.mean(list(target_asr.values()))) if target_asr else None
                early_stop = average is not None and average >= 95.0
                record = dict(memory, decisions=decisions,
                              actual_operator_samples=self.num_sample_operator,
                              actual_neighbor_samples=self.num_sample_neighbor,
                              actual_gradient_evaluations=1 + self.num_sample_operator * self.num_sample_neighbor,
                              alpha_255=self.alpha * 255, source_clean_correct=int(eligible.sum()),
                              gamma_mode=self.controller.gamma_mode,
                              gamma_effect_vs_fixed_fraction=gamma_feedback["gamma_effect_vs_fixed_fraction"],
                              source_asr_all_before=before["asr_all"], source_asr_all_after=after["asr_all"],
                              target_asr=target_asr, target_mean_asr=average,
                              stop_reason="target_mean_asr_ge_95" if early_stop else ("max_rounds" if round_index == 10 else None),
                              linf_255=delta.abs().max().item() * 255,
                              exported_linf_255=(exported-clean).abs().max().item() * 255,
                              seconds=time.monotonic() - started, **ops_accounting,
                              **dict(info, completed_rounds=round_index))
                records.append(record)
                self.emit(dict(record, event="round_complete"))
            if early_stop:
                break
        return exported.detach().cpu(), records
