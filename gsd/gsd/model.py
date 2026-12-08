"""GSDModel — Generative Speech Dynamics.

    p_theta(a_t | a_<t, T, C, V, S_t, U_<=t)          next audio latent frame
    S_t = f_theta(S_{t-1}, C_t, U_t, a_{t-1}, z_t)      dynamic speech state

Data flow for one frame t (identical in training and streaming inference):

    obs_t   = [a_{t-1}, lung_t, partner_{t-1}, vad_{t-1}]       what is known before frame t
    S_t     = DynamicSpeechState(obs_t, S_{t-1}; mu(c))          drift + GRU update + OU noise
    x_t     = W_a a_{t-1} + W_s S_t + Duplex(partner_{t-1})      backbone input
    h_t     = CausalTransformer(x_<=t; AdaLN(c); cross-attn to memory)
    a_t     ~ FlowHead(noise; [h_t, S_t])                         continuous latent, no quantisation
    heads   : stop, prosody (F0/voicing/energy), breath/pause, VAP turn-taking, articulators

with global conditioning c = MLP([Voice DNA g, z_conv, z_utt]) (+ language embedding) and memory =
[sink, text tokens (+ z_word of their word), semantic embeddings, compressed speech memory].

Several languages (``model.languages: [ru, uk]``): a learned language embedding is added to every
text symbol (the same letter sounds different in Russian and Ukrainian) and to c (accent, rhythm).
Both are zero-initialised, so a model warm-started from a one-language checkpoint starts unchanged.

The same weights serve the reading mode (full text known, lookahead=None) and the live mode (text
arrives incrementally, ``update_text``; train with ``text.lookahead`` set) — one core, two modes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from gsd.config import GSDConfig, LossConfig, ModelConfig, config_from_dict, config_to_dict
from gsd.conversation.full_duplex import DuplexFusion
from gsd.conversation.speech_memory import SELF, SpeechMemory
from gsd.conversation.turn_taking import VAPHead, vap_loss
from gsd.core.continuous_audio import LatentNormalizer, shift_right
from gsd.core.flow_matching import FlowHead
from gsd.core.stochastic_state import (
    CorrelatedNoise,
    DynamicSpeechState,
    HierarchicalLatents,
    ou_sequence,
    reparameterize,
    rho_from_timescale,
)
from gsd.core.transformer import CausalTransformer, TransformerCache
from gsd.training.losses import (
    cosine_distance,
    grouped_mmd,
    guided_attention_loss,
    kl_weight,
    masked_mean,
    stop_targets,
)
from gsd.voice.breath_dynamics import BREATH, BreathPauseHead, LungReservoir, loudness_from_energy
from gsd.voice.coarticulation import PhoneticContextEncoder, broadcast_words, word_pool
from gsd.voice.identity_encoder import VoiceDNA
from gsd.voice.prosody_engine import ProminenceHead, ProsodyHead, prosody_loss

MEM_TEXT, MEM_SEMANTIC, MEM_SPEECH = 0, 1, 2


def _masked_avg(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


@dataclass
class GenerationState:
    """Everything needed to continue generating frame by frame (one utterance)."""

    batch_size: int
    cond: torch.Tensor  # (B2, d): B rows, or 2B rows [cond; uncond] with classifier-free guidance
    memory: torch.Tensor  # (B2, M, d)
    memory_mask: torch.Tensor  # (B2, M)
    cache: TransformerCache
    s: torch.Tensor  # (B, Ds) dynamic speech state
    mu: torch.Tensor  # (B, Ds) intent target of the state
    prev: torch.Tensor  # (B, Da) previous frame (normalised latent space) or BOS
    lung: torch.Tensor  # (B,) breath reservoir level
    z: dict  # hierarchical latents used for this utterance
    voice: torch.Tensor  # (B, Dv) Voice DNA
    temperature: float = 0.7  # flow noise variance
    guidance: float = 1.0
    flow_steps: int = 8
    temperatures: tuple = (1.0, 0.8, 0.8)
    state_noise_scale: float = 0.0
    frame_noise: Optional[CorrelatedNoise] = None
    state_noise: Optional[CorrelatedNoise] = None
    semantic: Optional[torch.Tensor] = None
    semantic_mask: Optional[torch.Tensor] = None
    speech: Optional[torch.Tensor] = None
    speech_mask: Optional[torch.Tensor] = None
    frames: int = 0
    finished: Optional[torch.Tensor] = None
    extra: dict = field(default_factory=dict)

    @property
    def cfg_active(self) -> bool:
        return self.cond.shape[0] == 2 * self.batch_size


class GSDModel(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        d, Da = cfg.d_model, cfg.latent_dim
        hc = cfg.hierarchy

        self.normalizer = LatentNormalizer(Da)
        # conditioning ---------------------------------------------------------------------------
        self.text_encoder = PhoneticContextEncoder(vocab_size, d, cfg.text)
        self.voice = VoiceDNA(Da, cfg.voice)
        self.hierarchy = HierarchicalLatents(Da, d, cfg.voice.dim, hc, n_heads=cfg.n_heads)
        self.speech_memory = SpeechMemory(Da, d, cfg.memory_tokens, cfg.n_heads, cfg.memory_max_utts)
        self.semantic_proj = nn.Linear(cfg.text.semantic_dim, d) if cfg.text.semantic_dim > 0 else None
        self.memory_type = nn.Embedding(3, d)
        self.memory_sink = nn.Parameter(torch.randn(1, d) * 0.02)  # always-valid memory slot
        self.word_latent_proj = nn.Linear(hc.word_dim, d)
        cond_in = cfg.voice.dim + hc.conv_dim + hc.utt_dim
        self.cond_proj = nn.Sequential(nn.Linear(cond_in, d), nn.SiLU(), nn.Linear(d, d))
        self.languages = tuple(cfg.languages) or ("ru",)
        self.lang_text = self.lang_cond = None
        if len(self.languages) > 1:
            self.lang_text = nn.Embedding(len(self.languages), d)
            self.lang_cond = nn.Embedding(len(self.languages), d)
            nn.init.zeros_(self.lang_text.weight)
            nn.init.zeros_(self.lang_cond.weight)
        # dynamics -------------------------------------------------------------------------------
        self.obs_dim = Da + (1 if cfg.use_breath else 0) + (Da + 1 if cfg.duplex else 0)
        self.state = DynamicSpeechState(self.obs_dim, d, cfg.state)
        self.bos = nn.Parameter(torch.zeros(Da))
        self.in_latent = nn.Linear(Da, d)
        self.in_state = nn.Linear(cfg.state.dim, d)
        self.duplex_fusion = DuplexFusion(Da, d) if cfg.duplex else None
        self.backbone = CausalTransformer(
            d,
            cfg.n_layers,
            cfg.n_heads,
            cond_dim=d,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            cross_every=cfg.cross_attention_every,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        self.flow = FlowHead(Da, d + cfg.state.dim, cfg.flow.width, cfg.flow.n_layers, cfg.flow.time_sampling)
        # heads ----------------------------------------------------------------------------------
        self.stop_head = nn.Linear(d, 1)
        self.prosody_head = ProsodyHead(d, cfg.prosody_subframes)
        self.prominence_head = ProminenceHead(d, hc.word_dim)
        self.breath_head = BreathPauseHead(d) if cfg.use_breath else None
        self.vap_head = VAPHead(d) if cfg.duplex else None
        self.artic_head = (
            nn.Linear(d, cfg.articulatory_dim * cfg.prosody_subframes) if cfg.articulatory_dim > 0 else None
        )
        self.lung = LungReservoir()
        self.state_rho = rho_from_timescale(cfg.state.noise_tau_s, cfg.frame_rate)
        # discourse features -> word and token features; zero at start, created last so that adding
        # them leaves the initialisation of every other module unchanged
        self.context_proj = None
        if cfg.context_features > 0:
            self.context_proj = nn.Linear(cfg.context_features, d)
            nn.init.zeros_(self.context_proj.weight)
            nn.init.zeros_(self.context_proj.bias)

    # ==========================================================================================
    # Latent space
    # ==========================================================================================
    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.normalizer.set_stats(mean, std)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer.normalize(x)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer.denormalize(x)

    @property
    def device(self) -> torch.device:
        return self.bos.device

    # ==========================================================================================
    # Conditioning
    # ==========================================================================================
    def language_ids(self, codes: Union[str, Sequence[Optional[str]], None], batch_size: int = 1) -> torch.Tensor:
        """Language codes -> (B,) indices into ``cfg.languages`` (None/"" -> the first language)."""
        from gsd.text.languages import language_index

        if codes is None or isinstance(codes, str):
            codes = [codes] * batch_size
        return torch.as_tensor([language_index(self.languages, c) for c in codes], dtype=torch.long, device=self.device)

    def encode_text(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        word_ids: torch.Tensor,
        n_words: int,
        hint: Optional[torch.Tensor] = None,
        hint_mask: Optional[torch.Tensor] = None,
        lookahead: Optional[int] = -1,
        lang_ids: Optional[torch.Tensor] = None,
        word_context: Optional[torch.Tensor] = None,
    ):
        """word_context: (B, W, context_features) discourse features (gsd.text.context), optional."""
        lang = self.lang_text(lang_ids) if self.lang_text is not None and lang_ids is not None else None
        h = self.text_encoder(tokens, token_mask, hint, hint_mask, lookahead, cond=lang)
        words = word_pool(h, word_ids, n_words)
        if self.context_proj is not None and word_context is not None and n_words > 0:
            ctx = self.context_proj(word_context[:, :n_words].to(h))
            words = words + ctx
            h = h + broadcast_words(ctx, word_ids)
        return h, _masked_avg(h, token_mask), words

    def voice_embedding(
        self,
        ref_latents: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        voice_ids: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        drop: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Voice DNA from raw reference latents and/or the table of enrolled voices (id -1 = unknown)."""
        ref = self.normalize(ref_latents) if ref_latents is not None else None
        if ref is not None and ref_mask is None:
            ref_mask = torch.ones(ref.shape[:2], dtype=torch.bool, device=ref.device)
        g = self.voice(ref, ref_mask, None, batch_size=batch_size)
        if voice_ids is not None and self.voice.table is not None:
            known = voice_ids >= 0
            g = torch.where(known[:, None], self.voice.table(voice_ids.clamp_min(0)).to(g), g)
        if drop is not None:
            g = torch.where(drop[:, None], self.voice.null.to(g), g)
        return g

    def global_condition(self, voice: torch.Tensor, z: dict, lang_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.cond_proj(torch.cat([voice, z["conv"].to(voice), z["utt"].to(voice)], dim=-1))
        if self.lang_cond is not None and lang_ids is not None:
            c = c + self.lang_cond(lang_ids).to(c)
        return c

    def compress_utterance(self, latents: torch.Tensor, mask: Optional[torch.Tensor] = None, role: int = SELF):
        """Raw latents (B, T, Da) of a finished utterance -> speech memory tokens (B, n, d)."""
        if mask is None:
            mask = torch.ones(latents.shape[:2], dtype=torch.bool, device=latents.device)
        roles = torch.full((latents.shape[0],), int(role), dtype=torch.long, device=latents.device)
        return self.speech_memory.compress(self.normalize(latents), mask, roles)

    def build_memory(
        self,
        text_h: torch.Tensor,
        token_mask: torch.Tensor,
        word_ids: torch.Tensor,
        z_word: Optional[torch.Tensor] = None,
        semantic: Optional[torch.Tensor] = None,
        semantic_mask: Optional[torch.Tensor] = None,
        speech: Optional[torch.Tensor] = None,
        speech_mask: Optional[torch.Tensor] = None,
        text_drop: Optional[torch.Tensor] = None,
    ):
        """Memory = [sink | text tokens | semantic | speech memory]. Text tokens start at index 1."""
        B, _, d = text_h.shape
        dev = text_h.device
        parts = [self.memory_sink[None].expand(B, -1, -1).to(text_h)]
        masks = [torch.ones(B, 1, dtype=torch.bool, device=dev)]
        text = text_h + self.memory_type.weight[MEM_TEXT].to(text_h)
        if z_word is not None and z_word.shape[1] > 0:
            text = text + self.word_latent_proj(broadcast_words(z_word.to(text_h), word_ids))
        tmask = token_mask if text_drop is None else token_mask & ~text_drop[:, None]
        parts.append(text)
        masks.append(tmask)
        if semantic is not None and self.semantic_proj is not None and semantic.shape[1] > 0:
            smask = semantic_mask
            if smask is None:
                smask = torch.ones(semantic.shape[:2], dtype=torch.bool, device=dev)
            if text_drop is not None:
                smask = smask & ~text_drop[:, None]
            parts.append(self.semantic_proj(semantic.to(text_h)) + self.memory_type.weight[MEM_SEMANTIC].to(text_h))
            masks.append(smask)
        if speech is not None and speech.shape[1] > 0:
            parts.append(speech.to(text_h) + self.memory_type.weight[MEM_SPEECH].to(text_h))
            masks.append(speech_mask)
        return torch.cat(parts, dim=1), torch.cat(masks, dim=1)

    # ==========================================================================================
    # Frame-level dynamics (shared by training and streaming)
    # ==========================================================================================
    def _observation(self, prev, lung=None, partner_prev=None, partner_vad=None) -> torch.Tensor:
        parts = [prev]
        if self.cfg.use_breath:
            parts.append(lung[..., None].to(prev.dtype))
        if self.cfg.duplex:
            parts.append(partner_prev.to(prev.dtype))
            parts.append(partner_vad[..., None].to(prev.dtype))
        return torch.cat(parts, dim=-1)

    def _frame_input(self, prev, states, partner_prev=None, partner_vad=None) -> torch.Tensor:
        x = self.in_latent(prev) + self.in_state(states.to(prev.dtype))
        if self.duplex_fusion is not None:
            x = x + self.duplex_fusion(partner_prev.to(prev.dtype), partner_vad)
        return x

    def teacher_forced(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        lung: Optional[torch.Tensor] = None,
        partner: Optional[torch.Tensor] = None,
        partner_vad: Optional[torch.Tensor] = None,
        state_noise: Optional[torch.Tensor] = None,
        state_noise_scale: float = 0.0,
        mu: Optional[torch.Tensor] = None,
        s0: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> dict:
        """Run the whole sequence in parallel. ``x`` and ``partner`` are *normalised* latents (B, T, Da)."""
        B, T, Da = x.shape
        prev = shift_right(x, self.bos)
        if self.training and self.cfg.input_noise > 0:
            prev = prev + self.cfg.input_noise * torch.randn_like(prev)
        p_prev = v_prev = None
        if self.cfg.duplex:
            if partner is None:
                partner = torch.zeros_like(x)
            if partner_vad is None:
                partner_vad = torch.zeros(B, T, device=x.device, dtype=x.dtype)
            p_prev = shift_right(partner)
            v_prev = shift_right(partner_vad[..., None].to(x.dtype))[..., 0]
        if self.cfg.use_breath and lung is None:
            lung = torch.ones(B, T, device=x.device, dtype=x.dtype)
        obs = self._observation(prev, lung, p_prev, v_prev)
        states, s_final = self.state(obs, cond, s0=s0, noise=state_noise, noise_scale=state_noise_scale, mu=mu)
        inp = self._frame_input(prev, states, p_prev, v_prev)
        h, weights = self.backbone(inp, cond, memory, memory_mask, need_weights=need_weights)
        return {"h": h, "states": states, "state_final": s_final, "weights": weights, "lung": lung}

    def lung_from_targets(self, batch: dict, B: int, T: int, device) -> torch.Tensor:
        """Breath reservoir trajectory (level before each frame) from measured prosody and breath labels."""
        if batch.get("vuv") is None or batch.get("energy") is None:
            return torch.ones(B, T, device=device)
        pm = batch.get("prosody_mask")
        pm = torch.ones(B, T, dtype=torch.bool, device=device) if pm is None else pm
        pmf = pm.float()
        phon = batch["vuv"].float().mean(-1) * pmf
        loud = loudness_from_energy(batch["energy"].float().mean(-1)) * pmf
        breath = batch.get("breath")
        inhale = (breath == BREATH).float() if breath is not None else torch.zeros_like(phon)
        return self.lung.simulate(phon, loud, inhale)

    # ==========================================================================================
    # Training
    # ==========================================================================================
    def _training_hints(self, batch: dict):
        """Expose measured word prominence for a random subset of words (teaches *emphasis* control)."""
        p = self.cfg.hierarchy.prominence_hint_prob
        prom, pmask = batch.get("prominence"), batch.get("prominence_mask")
        word_ids = batch["word_ids"]
        emphasis = batch.get("emphasis")
        if prom is None or pmask is None or prom.shape[1] == 0 or not self.training or p <= 0:
            if emphasis is not None and emphasis.any():
                return emphasis.float() * 1.5, emphasis > 0
            return None, None
        B, W = prom.shape
        use = torch.rand(B, 1, device=prom.device) < p
        reveal = (torch.rand(B, W, device=prom.device) < 0.5) & pmask & use
        tok_hint = broadcast_words(prom[..., None].float(), word_ids)[..., 0]
        tok_mask = broadcast_words(reveal[..., None].float(), word_ids)[..., 0] > 0.5
        return tok_hint, tok_mask

    def compute_losses(
        self,
        batch: dict,
        step: int = 0,
        loss_cfg: Optional[LossConfig] = None,
        aux: Optional[dict] = None,
    ):
        """Returns (total loss, dict of detached logs). ``aux`` may hold frozen 'speaker'/'recognizer'."""
        lc = loss_cfg or LossConfig()
        cfg = self.cfg
        x = self.normalize(batch["latents"].float())
        mask = batch["latent_mask"].bool()
        B, T, Da = x.shape
        dev = x.device
        logs: dict = {}

        if self.training:
            u = torch.rand(B, device=dev)
            text_drop = u < cfg.text_dropout
            voice_drop = text_drop | (torch.rand(B, device=dev) < cfg.voice_dropout)
        else:
            text_drop = voice_drop = None

        # text, voice, hierarchy ------------------------------------------------------------------
        word_mask = batch["word_mask"].bool()
        W = word_mask.shape[1]
        hint, hint_mask = self._training_hints(batch)
        lang = batch.get("lang_ids")
        if lang is None and self.lang_text is not None:
            lang = torch.zeros(B, dtype=torch.long, device=dev)
        text_h, summary, word_feats = self.encode_text(
            batch["tokens"], batch["token_mask"], batch["word_ids"], W, hint, hint_mask, lang_ids=lang,
            word_context=batch.get("word_context"),
        )
        g = self.voice_embedding(batch.get("ref_latents"), batch.get("ref_mask"), batch.get("voice_ids"), B, voice_drop)
        ctx = batch.get("ctx_latents")
        ctx_n = ctx_mask = ctx_self = None
        if ctx is not None and ctx.shape[1] > 0:
            ctx_n = self.normalize(ctx.float())
            ctx_mask = batch["ctx_mask"].bool()
            roles = batch.get("ctx_role", torch.zeros(B, dtype=torch.long, device=dev))
            ctx_self = ctx_mask & (roles == SELF)[:, None]  # conversation latent: own speech only
        z, kl, stats = self.hierarchy.forward_train(
            x,
            mask,
            summary,
            g,
            word_feats,
            batch.get("word_spans"),
            word_mask,
            batch.get("span_mask"),
            ctx_n,
            ctx_self,
        )
        c = self.global_condition(g, z, lang)  # the language stays in both CFG branches
        speech = speech_mask = None
        if ctx_n is not None:
            tok = self.speech_memory.compress(ctx_n, ctx_mask, batch.get("ctx_role", torch.zeros(B, dtype=torch.long, device=dev)))
            speech, speech_mask = self.speech_memory.assemble([tok], [ctx_mask.any(-1)])
        memory, memory_mask = self.build_memory(
            text_h,
            batch["token_mask"],
            batch["word_ids"],
            z.get("word"),
            batch.get("semantic"),
            batch.get("semantic_mask"),
            speech,
            speech_mask,
            text_drop,
        )

        # frame dynamics ---------------------------------------------------------------------------
        lung = self.lung_from_targets(batch, B, T, dev) if cfg.use_breath else None
        partner = batch.get("partner_latents")
        partner = self.normalize(partner.float()) if partner is not None else None
        state_noise = None
        if self.training and cfg.state.train_noise > 0:
            state_noise = ou_sequence(B, T, cfg.state.dim, self.state_rho, device=dev)
        out = self.teacher_forced(
            x,
            c,
            memory,
            memory_mask,
            lung=lung,
            partner=partner,
            partner_vad=batch.get("partner_vad"),
            state_noise=state_noise,
            state_noise_scale=cfg.state.train_noise,
            need_weights=lc.guided_attention > 0,
        )
        h, states = out["h"], out["states"]

        # 2. acoustic: flow matching ----------------------------------------------------------------
        cond = torch.cat([h, states.to(h.dtype)], dim=-1)
        per_item, x1_hat, tau = self.flow.loss(x[mask], cond[mask], cfg.flow.batch_multiplier)
        l_flow = per_item.mean()
        total = lc.flow * l_flow
        logs["flow"] = l_flow.detach()

        # 5. temporal: stop -------------------------------------------------------------------------
        if lc.stop > 0:
            tgt = stop_targets(mask, batch.get("is_end"))
            logit = self.stop_head(h).squeeze(-1).float()
            pw = torch.tensor(lc.stop_pos_weight, device=dev)
            l_stop = masked_mean(F.binary_cross_entropy_with_logits(logit, tgt, pos_weight=pw, reduction="none"), mask)
            total = total + lc.stop * l_stop
            logs["stop"] = l_stop.detach()

        # 4. prosody --------------------------------------------------------------------------------
        pmask = mask & batch["prosody_mask"].bool() if "prosody_mask" in batch else mask
        if lc.prosody > 0 and batch.get("logf0") is not None:
            pred = self.prosody_head(h.float())
            l_pros, plogs = prosody_loss(pred, batch["logf0"].float(), batch["vuv"].float(), batch["energy"].float(), pmask)
            total = total + lc.prosody * l_pros
            logs.update(plogs)

        # 6. distribution: KL to learned priors (+ MMD calibration) ----------------------------------
        if kl:
            w_kl = kl_weight(step, lc.kl, lc.kl_warmup_steps)
            l_kl = sum(v[0] for v in kl.values())
            total = total + w_kl * l_kl
            for name, (_, raw) in kl.items():
                logs[f"kl_{name}"] = raw.detach()
        if lc.distribution > 0 and batch.get("group") is not None:
            mu_q, lv_q = stats["utt_post"]
            mu_p, lv_p = stats["utt_prior"]
            l_mmd = grouped_mmd(reparameterize(mu_q, lv_q).detach(), reparameterize(mu_p, lv_p), batch["group"])
            total = total + lc.distribution * l_mmd
            logs["mmd"] = l_mmd.detach()

        # 5. temporal: interpretable state probes + smoothness ----------------------------------------
        if lc.state_probe > 0 and batch.get("state_targets") is not None:
            pred = self.state.probe(states.float())
            l_probe = masked_mean((pred - batch["state_targets"].float()) ** 2, pmask)
            total = total + lc.state_probe * l_probe
            logs["state_probe"] = l_probe.detach()
        if lc.state_smooth > 0 and T > 1:
            diff = (states[:, 1:] - states[:, :-1]).float().pow(2).mean(-1)
            l_smooth = masked_mean(diff, mask[:, 1:] & mask[:, :-1])
            total = total + lc.state_smooth * l_smooth
            logs["state_smooth"] = l_smooth.detach()

        # 4. prosody: word prominence and breath -------------------------------------------------------
        if lc.prominence > 0 and "word" in z and batch.get("prominence") is not None and W > 0:
            wm = word_mask & batch["prominence_mask"].bool()
            pred = self.prominence_head(word_feats, z["word"].to(word_feats))
            l_prom = masked_mean((pred.float() - batch["prominence"].float()) ** 2, wm)
            total = total + lc.prominence * l_prom
            logs["prominence"] = l_prom.detach()
        if self.breath_head is not None and lc.breath > 0 and batch.get("breath") is not None:
            labels = batch["breath"].long().masked_fill(~pmask, -100)
            if (labels >= 0).any():
                logits = self.breath_head(h, out["lung"]).float()
                l_breath = F.cross_entropy(logits.reshape(-1, 3), labels.reshape(-1), ignore_index=-100)
                total = total + lc.breath * l_breath
                logs["breath"] = l_breath.detach()

        # 7. dialogue timing ----------------------------------------------------------------------------
        if self.vap_head is not None and lc.vap > 0 and batch.get("vap_labels") is not None:
            l_vap = vap_loss(self.vap_head(h).float(), batch["vap_labels"].long(), batch["vap_valid"].bool() & mask)
            total = total + lc.vap * l_vap
            logs["vap"] = l_vap.detach()

        # articulatory targets (Articulatory DDSP / SPARC features) ------------------------------------
        if self.artic_head is not None and lc.articulatory > 0 and batch.get("artic") is not None:
            am = mask & batch["artic_mask"].bool()
            l_art = masked_mean((self.artic_head(h).float() - batch["artic"].float()).abs(), am)
            total = total + lc.articulatory * l_art
            logs["articulatory"] = l_art.detach()

        # 1 + 3. semantic / speaker losses through frozen latent-domain models ---------------------------
        if aux and ((lc.speaker > 0 and "speaker" in aux) or (lc.semantic > 0 and "recognizer" in aux)):
            reliable = (tau > lc.aux_min_tau)[:, None]
            est = torch.where(reliable, x1_hat.to(x.dtype), x[mask])
            full = x.masked_scatter(mask[..., None].expand_as(x), est)
            if lc.speaker > 0 and "speaker" in aux:
                spk = aux["speaker"]
                with torch.no_grad():
                    e_real = spk(x, mask)
                l_spk = cosine_distance(spk(full, mask), e_real)
                total = total + lc.speaker * l_spk
                logs["speaker"] = l_spk.detach()
            if lc.semantic > 0 and "recognizer" in aux:
                keep = ~text_drop if text_drop is not None else torch.ones(B, dtype=torch.bool, device=dev)
                if keep.any():
                    l_sem = aux["recognizer"].ctc_loss(
                        full[keep], mask[keep], batch["tokens"][keep], batch["token_mask"][keep]
                    )
                    total = total + lc.semantic * l_sem
                    logs["semantic"] = l_sem.detach()

        # 1. alignment: guided attention ---------------------------------------------------------------
        if lc.guided_attention > 0 and out["weights"] is not None:
            L = batch["tokens"].shape[1]
            tmask = batch["token_mask"].bool()
            if text_drop is not None:
                tmask = tmask & ~text_drop[:, None]
            l_ga = guided_attention_loss(out["weights"][:, :, 1 : 1 + L], mask, tmask, lc.guided_attention_sigma)
            total = total + lc.guided_attention * l_ga
            logs["guided_attention"] = l_ga.detach()

        logs["loss"] = total.detach()
        return total, logs

    # ==========================================================================================
    # Streaming inference
    # ==========================================================================================
    @torch.no_grad()
    def prepare(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        word_ids: torch.Tensor,
        word_mask: torch.Tensor,
        emphasis: Optional[torch.Tensor] = None,
        emphasis_strength: float = 1.5,
        ref_latents: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        voice: Optional[torch.Tensor] = None,
        voice_ids: Optional[torch.Tensor] = None,
        speech: Optional[torch.Tensor] = None,
        speech_mask: Optional[torch.Tensor] = None,
        semantic: Optional[torch.Tensor] = None,
        semantic_mask: Optional[torch.Tensor] = None,
        z: Optional[dict] = None,
        temperatures: Sequence[float] = (1.0, 0.8, 0.8),
        temperature: float = 0.7,
        guidance: float = 1.0,
        flow_steps: Optional[int] = None,
        frame_noise_tau_s: float = 0.0,
        state: Optional[torch.Tensor] = None,
        steer: Optional[dict] = None,
        state_noise_scale: Optional[float] = None,
        lookahead: Optional[int] = -1,
        generator: Optional[torch.Generator] = None,
        lang_ids: Optional[torch.Tensor] = None,
        word_context: Optional[torch.Tensor] = None,
    ) -> GenerationState:
        """Set up generation of one utterance.

        z: optional dict with any of "conv" (B, Dc), "utt" (B, Du), "word" (B, W, Dw) to fix levels of
        the hierarchy (e.g. keep z_conv for a whole conversation). state: carried-over S from the end
        of the previous utterance (continuity). steer: {"energy": 0.5, ...} target values for the
        interpretable state dimensions (the state drifts towards them, it does not jump).
        lang_ids: (B,) indices into ``cfg.languages`` (see ``language_ids``); None = the first language.
        word_context: (B, W, cfg.context_features) discourse features of the words (gsd.text.context).
        """
        cfg = self.cfg
        B = tokens.shape[0]
        dev = tokens.device
        token_mask = token_mask.bool()
        word_mask = word_mask.bool()
        W = word_mask.shape[1]
        hint = hint_mask = None
        if emphasis is not None and emphasis.any():
            hint, hint_mask = emphasis.float() * emphasis_strength, emphasis > 0
        if lang_ids is None and self.lang_text is not None:
            lang_ids = torch.zeros(B, dtype=torch.long, device=dev)
        text_h, summary, word_feats = self.encode_text(
            tokens, token_mask, word_ids, W, hint, hint_mask, lookahead, lang_ids, word_context
        )
        if voice is None:
            voice = self.voice_embedding(ref_latents, ref_mask, voice_ids, B)
        elif voice.dim() == 1:
            voice = voice[None].expand(B, -1)
        voice = voice.to(text_h)
        z = dict(z or {})
        zz = self.hierarchy.sample_prior(
            summary,
            voice,
            word_feats if W > 0 else None,
            word_mask,
            tuple(temperatures),
            z_conv=z.get("conv"),
            z_utt=z.get("utt"),
            z_word=z.get("word"),
        )
        c = self.global_condition(voice, zz, lang_ids)
        memory, mmask = self.build_memory(text_h, token_mask, word_ids, zz.get("word"), semantic, semantic_mask, speech, speech_mask)
        if guidance != 1.0:
            c_u = self.global_condition(self.voice.null[None].expand(B, -1).to(voice), zz, lang_ids)
            _, mmask_u = self.build_memory(
                text_h, token_mask, word_ids, zz.get("word"), semantic, semantic_mask, speech, speech_mask,
                text_drop=torch.ones(B, dtype=torch.bool, device=dev),
            )
            c = torch.cat([c, c_u], dim=0)
            memory = torch.cat([memory, memory], dim=0)
            mmask = torch.cat([mmask, mmask_u], dim=0)
        init, mu = self.state.initial(c[:B])
        if steer:
            mu = self.state.steer_target(mu, steer)
        s = init if state is None else state.to(init)
        noise_scale = cfg.state.infer_noise if state_noise_scale is None else state_noise_scale
        frame_rho = rho_from_timescale(frame_noise_tau_s, cfg.frame_rate)
        gs = GenerationState(
            batch_size=B,
            cond=c,
            memory=memory,
            memory_mask=mmask,
            cache=self.backbone.new_cache(),
            s=s,
            mu=mu,
            prev=self.bos[None].expand(B, -1).to(text_h),
            lung=torch.full((B,), self.lung.init, device=dev),
            z=zz,
            voice=voice,
            temperature=temperature,
            guidance=guidance,
            flow_steps=flow_steps or cfg.flow.steps,
            temperatures=tuple(temperatures),
            state_noise_scale=noise_scale,
            frame_noise=CorrelatedNoise((B, cfg.latent_dim), frame_rho, device=dev, generator=generator),
            state_noise=CorrelatedNoise((B, cfg.state.dim), self.state_rho, device=dev, generator=generator),
            semantic=semantic,
            semantic_mask=semantic_mask,
            speech=speech,
            speech_mask=speech_mask,
            finished=torch.zeros(B, dtype=torch.bool, device=dev),
        )
        gs.extra["text_len"] = token_mask.sum(1)
        gs.extra["lang_ids"] = lang_ids
        return gs

    @torch.no_grad()
    def update_text(
        self,
        gs: GenerationState,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        word_ids: torch.Tensor,
        word_mask: torch.Tensor,
        emphasis: Optional[torch.Tensor] = None,
        emphasis_strength: float = 1.5,
        lookahead: Optional[int] = -1,
        word_context: Optional[torch.Tensor] = None,
    ) -> None:
        """Live mode: the text grew (or was corrected). Re-encode it and keep generating seamlessly.

        Word latents already drawn for earlier words are kept, so their realisation does not change.
        """
        B = gs.batch_size
        token_mask = token_mask.bool()
        word_mask = word_mask.bool()
        W = word_mask.shape[1]
        hint = hint_mask = None
        if emphasis is not None and emphasis.any():
            hint, hint_mask = emphasis.float() * emphasis_strength, emphasis > 0
        text_h, _, word_feats = self.encode_text(
            tokens, token_mask, word_ids, W, hint, hint_mask, lookahead, gs.extra.get("lang_ids"), word_context
        )
        if W > 0:
            mu, lv = self.hierarchy.prior_word(word_feats, word_mask, gs.z["utt"])
            zw = reparameterize(mu, lv, gs.temperatures[2])
            old = gs.z.get("word")
            if old is not None and old.shape[1] > 0:
                k = min(old.shape[1], W)
                zw[:, :k] = old[:, :k]
            gs.z["word"] = zw
        memory, mmask = self.build_memory(
            text_h, token_mask, word_ids, gs.z.get("word"), gs.semantic, gs.semantic_mask, gs.speech, gs.speech_mask
        )
        if gs.cfg_active:
            _, mmask_u = self.build_memory(
                text_h, token_mask, word_ids, gs.z.get("word"), gs.semantic, gs.semantic_mask, gs.speech, gs.speech_mask,
                text_drop=torch.ones(B, dtype=torch.bool, device=tokens.device),
            )
            memory = torch.cat([memory, memory], dim=0)
            mmask = torch.cat([mmask, mmask_u], dim=0)
        gs.memory, gs.memory_mask = memory, mmask
        gs.cache.reset_memory()
        gs.extra["text_len"] = token_mask.sum(1)

    @torch.no_grad()
    def step(
        self,
        gs: GenerationState,
        partner: Optional[torch.Tensor] = None,
        partner_vad: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        force_frame: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        """Generate one frame (80 ms at 12.5 Hz). Returns (raw latent (B, Da), info dict).

        partner / partner_vad: the partner's *previous* frame (raw latent) and voice activity — what was
        heard while the agent produced its last frame (full-duplex). force_frame: raw latent to feed
        back instead of the generated one (teacher forcing, audio-prompt prefill).
        """
        B = gs.batch_size
        cfg = self.cfg
        prev = gs.prev
        pp = pv = None
        if cfg.duplex:
            pp = self.normalize(partner.float()) if partner is not None else torch.zeros_like(prev)
            pv = partner_vad.float() if partner_vad is not None else torch.zeros(B, device=prev.device)
        obs = self._observation(prev, gs.lung, pp, pv)
        eps_s = gs.state_noise.next() if (gs.state_noise is not None and gs.state_noise_scale > 0) else None
        s = self.state.step(self.state.encode_obs(obs), gs.s, gs.mu, eps_s, gs.state_noise_scale)
        inp = self._frame_input(prev, s, pp, pv)[:, None]
        if gs.cfg_active:
            inp = torch.cat([inp, inp], dim=0)
        h, weights = self.backbone(inp, gs.cond, gs.memory, gs.memory_mask, gs.cache, need_weights=return_attention)
        h = h[:, 0]
        hc = h[:B]
        fcond = torch.cat([hc, s.to(hc)], dim=-1)
        fcond_u = torch.cat([h[B:], s.to(hc)], dim=-1) if gs.cfg_active else None
        if noise is None:
            noise = gs.frame_noise.next() if gs.frame_noise is not None else torch.randn(B, cfg.latent_dim, device=hc.device)
        x = self.flow.sample(fcond, noise, gs.flow_steps, gs.temperature, fcond_u, gs.guidance)

        info: dict = {"h": hc, "state": s}
        info["stop_prob"] = torch.sigmoid(self.stop_head(hc).squeeze(-1).float())
        pros = self.prosody_head(hc.float())
        info["vuv_prob"] = torch.sigmoid(pros["vuv_logit"])
        info["logf0"] = pros["logf0"]
        info["energy"] = pros["energy"]
        if self.breath_head is not None:
            bp = torch.softmax(self.breath_head(hc, gs.lung).float(), dim=-1)
            info["breath_probs"] = bp
            info["lung"] = gs.lung
            phon = info["vuv_prob"].mean(-1)
            loud = loudness_from_energy(pros["energy"].mean(-1))
            gs.lung = self.lung.step(gs.lung, phon, loud, bp[:, BREATH])
        if self.vap_head is not None:
            info["vap"] = self.vap_head.summary(self.vap_head(hc))
        if return_attention and weights is not None:
            info["attention"] = weights[:B, 0]
        if force_frame is not None:
            x = self.normalize(force_frame.float()).to(x)
        gs.s = s
        gs.prev = x
        gs.frames += 1
        return self.denormalize(x), info

    @torch.no_grad()
    def prefill(self, gs: GenerationState, latents: torch.Tensor) -> None:
        """Feed an audio prompt (raw latents (B, T, Da)) through the cache, Pocket-TTS style."""
        for t in range(latents.shape[1]):
            self.step(gs, force_frame=latents[:, t])

    @torch.no_grad()
    def generate(
        self,
        gs: GenerationState,
        max_frames: int,
        min_frames: int = 2,
        stop_threshold: float = 0.5,
        frames_after_stop: int = 1,
        callback=None,
    ):
        """Run ``step`` until every item stopped. Returns raw latents (B, T, Da) and lengths (B,)."""
        B = gs.batch_size
        dev = gs.prev.device
        stop_at = torch.full((B,), -1, dtype=torch.long, device=dev)
        frames = []
        for t in range(max_frames):
            x, info = self.step(gs)
            frames.append(x)
            if callback is not None:
                callback(t, x, info)
            newly = (stop_at < 0) & (info["stop_prob"] > stop_threshold) & (t + 1 >= min_frames)
            stop_at = torch.where(newly, torch.full_like(stop_at, t + 1 + frames_after_stop), stop_at)
            gs.finished = stop_at >= 0
            if bool(gs.finished.all()) and t + 1 >= int(stop_at.max()):
                break
        lat = torch.stack(frames, dim=1)
        T = lat.shape[1]
        lengths = torch.where(stop_at >= 0, stop_at, torch.full_like(stop_at, T)).clamp(max=T)
        return lat, lengths

    def max_frames_for_text(self, n_chars: int, chars_per_second: float = 8.0, margin_s: float = 2.0) -> int:
        return int(math.ceil(self.cfg.frame_rate * (margin_s + n_chars / chars_per_second)))


# ==============================================================================================
# Building, saving, loading
# ==============================================================================================


def build_model(cfg: GSDConfig, tokenizer=None) -> GSDModel:
    from gsd.text.tokenizer import build_tokenizer

    tok = tokenizer if tokenizer is not None else build_tokenizer(cfg.data.tokenizer)
    return GSDModel(cfg.model, tok.vocab_size)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> dict:
    out = {}
    for name, child in model.named_children():
        n = sum(p.numel() for p in child.parameters() if p.requires_grad or not trainable_only)
        if n:
            out[name] = n
    own = sum(p.numel() for n, p in model.named_parameters(recurse=False))
    if own:
        out["<own>"] = own
    out["total"] = sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
    return out


def save_checkpoint(
    path: Union[str, Path],
    model: GSDModel,
    cfg: GSDConfig,
    step: int = 0,
    ema: Optional[dict] = None,
    optimizer: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "kind": "gsd",
        "config": config_to_dict(cfg),
        "vocab_size": model.vocab_size,
        "model": model.state_dict(),
        "step": step,
    }
    if ema is not None:
        payload["ema"] = ema
    if optimizer is not None:
        payload["optimizer"] = optimizer
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path: Union[str, Path], device: Union[str, torch.device] = "cpu", use_ema: bool = True):
    """Returns (model in eval mode, GSDConfig, tokenizer)."""
    from gsd.text.tokenizer import build_tokenizer

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    tok = build_tokenizer(cfg.data.tokenizer)
    model = GSDModel(cfg.model, ckpt.get("vocab_size", tok.vocab_size))
    state = ckpt["ema"] if (use_ema and ckpt.get("ema")) else ckpt["model"]
    model.load_state_dict(state)
    return model.to(device).eval(), cfg, tok
