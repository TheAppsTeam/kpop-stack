"""Stochastic machinery of GSD.

1. ``CorrelatedNoise`` — stationary Ornstein–Uhlenbeck / AR(1) noise. Each sample is marginally
   N(0, I) but consecutive samples are correlated with coefficient rho = exp(-dt / tau). Used for
   frame-level variability (flow head noise) and for the slow drift of the dynamic state.

2. ``HierarchicalLatents`` — the Hierarchical Stochastic Engine. Three latent levels, trained as a
   conditional VAE with learned priors (in the spirit of CHiVE, Wan et al. 2019, and fully-hierarchical
   prosody modelling, Sun et al. 2020):
       z_conv  ~ p(z_conv)                              conversation: mood, manner
       z_utt   ~ p(z_utt  | text, voice, z_conv)        utterance: tempo, intonation plan
       z_word  ~ p(z_word | words in context, z_utt)    word: duration, stress, variant
   The fourth level (acoustic frame) is the flow head noise. Training samples from posteriors computed
   on real audio; inference samples from the priors with a temperature per level, so variability is
   *correlated within each level* (one calm z_utt colours the whole phrase).

3. ``DynamicSpeechState`` — S_t, the continuously evolving speaker state:
       S~_t = S_{t-1} + kappa * (mu - S_{t-1})        relaxation towards the intent target mu
       S_t  = GRU(obs_t, S~_t) + sigma * eps_t        update from what was just said/heard, + OU noise
   ``mu`` comes from the global conditioning (voice, z_conv, z_utt) and can be steered at runtime.
   The first dimensions are tied by diagonal probes to measurable quantities (F0 level/range, energy,
   activity, rate), which makes them interpretable and controllable.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

from gsd.config import HierarchyConfig, StateConfig
from gsd.core.transformer import EncoderBlock


# ----------------------------------------------------------------------------------------------
# Correlated noise
# ----------------------------------------------------------------------------------------------


def rho_from_timescale(tau_s: float, frame_rate: float) -> float:
    """AR(1) coefficient for a correlation time ``tau_s`` seconds at ``frame_rate`` Hz."""
    if tau_s <= 0:
        return 0.0
    return math.exp(-1.0 / (tau_s * frame_rate))


class CorrelatedNoise:
    """eps_t = rho * eps_{t-1} + sqrt(1 - rho^2) * xi_t  (stationary, unit marginal variance)."""

    def __init__(
        self,
        shape: Sequence[int],
        rho: float,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.float32,
    ):
        if not 0.0 <= rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        self.shape = tuple(shape)
        self.rho = float(rho)
        self.device = device
        self.generator = generator
        self.dtype = dtype
        self.state: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.state = None

    def next(self) -> torch.Tensor:
        xi = torch.randn(self.shape, generator=self.generator, device=self.device, dtype=self.dtype)
        if self.state is None or self.rho == 0.0:
            self.state = xi
        else:
            self.state = self.rho * self.state + math.sqrt(1.0 - self.rho**2) * xi
        return self.state


def ou_sequence(
    batch: int,
    length: int,
    dim: int,
    rho: float,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    noise = CorrelatedNoise((batch, dim), rho, device=device, generator=generator)
    return torch.stack([noise.next() for _ in range(length)], dim=1)


# ----------------------------------------------------------------------------------------------
# Gaussian helpers
# ----------------------------------------------------------------------------------------------


def mlp(in_dim: int, hidden: int, out_dim: int, n_hidden: int = 1) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


def split_gaussian(params: torch.Tensor, min_logvar: float = -8.0, max_logvar: float = 4.0):
    mu, logvar = params.chunk(2, dim=-1)
    return mu, logvar.clamp(min_logvar, max_logvar)


def reparameterize(
    mu: torch.Tensor, logvar: torch.Tensor, temperature: float = 1.0, noise: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(mu)
    return mu + temperature * torch.exp(0.5 * logvar) * noise


def kl_normal(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: Optional[torch.Tensor] = None,
    logvar_p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Elementwise KL(N(mu_q, var_q) || N(mu_p, var_p)); standard normal prior when omitted."""
    if mu_p is None:
        mu_p = torch.zeros_like(mu_q)
    if logvar_p is None:
        logvar_p = torch.zeros_like(logvar_q)
    return 0.5 * (logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1.0)


def free_bits(kl: torch.Tensor, mask: Optional[torch.Tensor] = None, free: float = 0.0):
    """Free-bits KL: per-dimension KL averaged over valid items, clamped from below by ``free``.

    Returns (clamped sum used for training, raw sum for logging). kl: (..., D); mask: kl.shape[:-1].
    """
    D = kl.shape[-1]
    flat = kl.reshape(-1, D).float()
    if mask is not None:
        m = mask.reshape(-1).float()
        n = m.sum()
        if n.item() == 0:
            zero = flat.sum() * 0.0
            return zero, zero
        per_dim = (flat * m[:, None]).sum(0) / n
    else:
        per_dim = flat.mean(0)
    return torch.clamp(per_dim, min=free).sum(), per_dim.sum()


class AttentivePooling(nn.Module):
    """Masked attentive statistics pooling: weighted mean and std of a sequence -> vector."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.proj = nn.Linear(2 * in_dim, out_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.score(x).squeeze(-1).float()
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        w = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0).to(x.dtype)[..., None]
        mean = (w * x).sum(1)
        std = ((w * (x - mean[:, None]) ** 2).sum(1) + 1e-5).sqrt()
        return self.proj(torch.cat([mean, std], dim=-1))


def span_mask(spans: torch.Tensor, length: int) -> torch.Tensor:
    """spans: (B, W, 2) [start, end) frame indices -> (B, W, length) boolean membership."""
    idx = torch.arange(length, device=spans.device)
    return (idx[None, None, :] >= spans[..., :1]) & (idx[None, None, :] < spans[..., 1:])


def span_stats(x: torch.Tensor, spans: torch.Tensor):
    """Mean / std of x (B, T, D) inside each span, and log-duration (B, W, 1)."""
    m = span_mask(spans, x.shape[1]).to(x.dtype)
    count = m.sum(-1, keepdim=True)
    safe = count.clamp_min(1.0)
    mean = (m @ x) / safe
    var = ((m @ (x * x)) / safe - mean**2).clamp_min(0.0)
    return mean, (var + 1e-5).sqrt(), torch.log(count.clamp_min(1.0))


# ----------------------------------------------------------------------------------------------
# Hierarchical Stochastic Engine
# ----------------------------------------------------------------------------------------------


class HierarchicalLatents(nn.Module):
    def __init__(self, latent_dim: int, d_model: int, voice_dim: int, cfg: HierarchyConfig, n_heads: int = 4):
        super().__init__()
        self.cfg = cfg
        h = d_model
        # posteriors q(z | audio, text)
        self.conv_pool = AttentivePooling(latent_dim, h)
        self.conv_post = mlp(h, h, 2 * cfg.conv_dim)
        self.utt_pool = AttentivePooling(latent_dim, h)
        self.utt_post = mlp(2 * h, h, 2 * cfg.utt_dim)
        self.word_post = mlp(2 * latent_dim + 1 + h, h, 2 * cfg.word_dim)
        # priors p(z | text, voice, higher levels)
        self.utt_prior = mlp(h + voice_dim + cfg.conv_dim, h, 2 * cfg.utt_dim)
        self.word_prior_in = nn.Linear(h + cfg.utt_dim, h)
        self.word_prior_blocks = nn.ModuleList(
            [EncoderBlock(h, max(1, min(n_heads, h // 32)), ffn_mult=2.0) for _ in range(cfg.word_prior_layers)]
        )
        self.word_prior_out = nn.Linear(h, 2 * cfg.word_dim)

    # -- priors ---------------------------------------------------------------------------------
    def prior_utt(self, text_summary: torch.Tensor, voice: torch.Tensor, z_conv: torch.Tensor):
        return split_gaussian(self.utt_prior(torch.cat([text_summary, voice, z_conv], dim=-1)))

    def prior_word(self, word_feats: torch.Tensor, word_mask: torch.Tensor, z_utt: torch.Tensor):
        W = word_feats.shape[1]
        h = self.word_prior_in(torch.cat([word_feats, z_utt[:, None].expand(-1, W, -1)], dim=-1))
        for block in self.word_prior_blocks:
            h = block(h, key_padding_mask=word_mask)
        return split_gaussian(self.word_prior_out(h))

    # -- posteriors -----------------------------------------------------------------------------
    def posterior(
        self,
        latents: torch.Tensor,
        latent_mask: torch.Tensor,
        text_summary: torch.Tensor,
        word_feats: Optional[torch.Tensor] = None,
        word_spans: Optional[torch.Tensor] = None,
        ctx_latents: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        out = {"utt": split_gaussian(self.utt_post(torch.cat([self.utt_pool(latents, latent_mask), text_summary], -1)))}
        if ctx_latents is not None and ctx_mask is not None and ctx_latents.shape[1] > 0:
            out["conv"] = split_gaussian(self.conv_post(self.conv_pool(ctx_latents, ctx_mask)))
            out["conv_valid"] = ctx_mask.any(-1)
        if word_feats is not None and word_spans is not None and word_spans.shape[1] > 0:
            mean, std, logdur = span_stats(latents, word_spans)
            out["word"] = split_gaussian(self.word_post(torch.cat([mean, std, logdur, word_feats], -1)))
        return out

    # -- training -------------------------------------------------------------------------------
    def forward_train(
        self,
        latents: torch.Tensor,
        latent_mask: torch.Tensor,
        text_summary: torch.Tensor,
        voice: torch.Tensor,
        word_feats: Optional[torch.Tensor] = None,
        word_spans: Optional[torch.Tensor] = None,
        word_mask: Optional[torch.Tensor] = None,
        span_mask: Optional[torch.Tensor] = None,
        ctx_latents: Optional[torch.Tensor] = None,
        ctx_mask: Optional[torch.Tensor] = None,
    ):
        """word_mask: word exists in the text; span_mask: word has an audio alignment span.

        Words without a span (no alignment available) get z_word from the prior and no KL.
        """
        B = latents.shape[0]
        fb = self.cfg.free_bits
        post = self.posterior(latents, latent_mask, text_summary, word_feats, word_spans, ctx_latents, ctx_mask)
        z: dict = {}
        kl: dict = {}
        stats: dict = {}
        z_conv_prior = torch.randn(B, self.cfg.conv_dim, device=latents.device, dtype=latents.dtype)
        if "conv" in post:
            mu, lv = post["conv"]
            valid = post["conv_valid"]
            z["conv"] = torch.where(valid[:, None], reparameterize(mu, lv), z_conv_prior)
            kl["conv"] = free_bits(kl_normal(mu, lv), valid, fb)
        else:
            z["conv"] = z_conv_prior
        mu_q, lv_q = post["utt"]
        z["utt"] = reparameterize(mu_q, lv_q)
        mu_p, lv_p = self.prior_utt(text_summary, voice, z["conv"])
        kl["utt"] = free_bits(kl_normal(mu_q, lv_q, mu_p, lv_p), None, fb)
        stats["utt_post"] = (mu_q, lv_q)
        stats["utt_prior"] = (mu_p, lv_p)
        if word_feats is not None and word_mask is not None and word_feats.shape[1] > 0:
            mu_p, lv_p = self.prior_word(word_feats, word_mask, z["utt"])
            z_prior = reparameterize(mu_p, lv_p)
            if "word" in post and span_mask is not None:
                mu_q, lv_q = post["word"]
                aligned = span_mask & word_mask
                z["word"] = torch.where(aligned[..., None], reparameterize(mu_q, lv_q), z_prior)
                kl["word"] = free_bits(kl_normal(mu_q, lv_q, mu_p, lv_p), aligned, fb)
            else:
                z["word"] = z_prior
        return z, kl, stats

    # -- inference ------------------------------------------------------------------------------
    @torch.no_grad()
    def sample_prior(
        self,
        text_summary: torch.Tensor,
        voice: torch.Tensor,
        word_feats: Optional[torch.Tensor] = None,
        word_mask: Optional[torch.Tensor] = None,
        temperatures: Sequence[float] = (1.0, 1.0, 1.0),
        z_conv: Optional[torch.Tensor] = None,
        z_utt: Optional[torch.Tensor] = None,
        z_word: Optional[torch.Tensor] = None,
    ) -> dict:
        t_conv, t_utt, t_word = temperatures
        B = text_summary.shape[0]
        if z_conv is None:
            z_conv = t_conv * torch.randn(B, self.cfg.conv_dim, device=text_summary.device, dtype=text_summary.dtype)
        if z_utt is None:
            mu, lv = self.prior_utt(text_summary, voice, z_conv)
            z_utt = reparameterize(mu, lv, t_utt)
        out = {"conv": z_conv, "utt": z_utt}
        if word_feats is not None and word_feats.shape[1] > 0:
            if z_word is None:
                mu, lv = self.prior_word(word_feats, word_mask, z_utt)
                z_word = reparameterize(mu, lv, t_word)
            out["word"] = z_word
        return out


# ----------------------------------------------------------------------------------------------
# Dynamic Speech State
# ----------------------------------------------------------------------------------------------


class DynamicSpeechState(nn.Module):
    def __init__(self, obs_dim: int, cond_dim: int, cfg: StateConfig):
        super().__init__()
        D = cfg.dim
        self.cfg = cfg
        self.dim = D
        self.target_names = tuple(cfg.targets)
        self.n_targets = len(self.target_names)
        if self.n_targets > D:
            raise ValueError("state.dim must be >= number of interpretable targets")
        self.obs_net = nn.Sequential(nn.Linear(obs_dim, 2 * D), nn.SiLU(), nn.Linear(2 * D, 2 * D))
        self.target_net = nn.Sequential(nn.Linear(cond_dim, 2 * D), nn.SiLU(), nn.Linear(2 * D, D))
        self.init_net = nn.Linear(cond_dim, D)
        k = min(max(cfg.init_kappa, 1e-4), 1 - 1e-4)
        self.kappa_logit = nn.Parameter(torch.full((D,), math.log(k / (1 - k))))
        self.cell = nn.GRUCell(2 * D, D)
        self.probe_scale = nn.Parameter(torch.ones(self.n_targets))
        self.probe_bias = nn.Parameter(torch.zeros(self.n_targets))

    def initial(self, cond: torch.Tensor):
        """Initial state and intent target mu from the global conditioning."""
        return torch.tanh(self.init_net(cond)), torch.tanh(self.target_net(cond))

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_net(obs)

    def step(
        self,
        obs_feat: torch.Tensor,
        s: torch.Tensor,
        mu: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        noise_scale: float = 0.0,
    ) -> torch.Tensor:
        kappa = torch.sigmoid(self.kappa_logit)
        s = s + kappa * (mu - s)
        s = self.cell(obs_feat, s)
        if noise is not None and noise_scale > 0:
            s = s + noise_scale * noise
        return s

    def forward(
        self,
        obs: torch.Tensor,
        cond: torch.Tensor,
        s0: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        noise_scale: float = 0.0,
        mu: Optional[torch.Tensor] = None,
    ):
        """obs[:, t] = what is known *before* frame t (previous latent, partner, breath reservoir).

        Returns states (B, T, D) where states[:, t] conditions the generation of frame t, and the final
        state (to be carried into the next utterance: continuity across turns).
        """
        x = self.encode_obs(obs)
        init, mu_default = self.initial(cond)
        mu = mu_default if mu is None else mu
        s = init if s0 is None else s0
        outs = []
        for t in range(obs.shape[1]):
            s = self.step(x[:, t], s, mu, None if noise is None else noise[:, t], noise_scale)
            outs.append(s)
        return torch.stack(outs, dim=1), s

    def probe(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., : self.n_targets] * self.probe_scale + self.probe_bias

    def steer_target(self, mu: torch.Tensor, values: dict) -> torch.Tensor:
        """Set interpretable target dims so the state *drifts* towards requested values.

        ``values`` maps target names (e.g. "energy") to probe-space values; inverted through the probes.
        """
        mu = mu.clone()
        for name, value in values.items():
            if name not in self.target_names:
                raise KeyError(f"Unknown state dimension '{name}'. Known: {self.target_names}")
            i = self.target_names.index(name)
            w = self.probe_scale[i]
            w = torch.where(w.abs() < 1e-3, torch.copysign(torch.full_like(w, 1e-3), w), w)  # keep the sign
            raw = (value - self.probe_bias[i]) / w
            mu[..., i] = raw.clamp(-0.99, 0.99)
        return mu
