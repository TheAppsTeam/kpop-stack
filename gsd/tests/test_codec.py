import torch

from gsd.codec.streaming import CausalConv1d, CausalConvTranspose1d
from gsd.codec.vae import LatentCodec, LogMel, MultiScaleSTFTDiscriminator, codec_generator_losses
from gsd.config import CodecConfig


def _small_codec():
    torch.manual_seed(0)
    return LatentCodec(CodecConfig(latent_dim=8, strides=(2, 4, 5), channels=8, max_channels=32)).eval()


def test_causal_conv_streaming_equivalence():
    torch.manual_seed(0)
    for stride, dil in [(1, 1), (1, 3), (2, 1), (4, 1)]:
        conv = CausalConv1d(3, 5, kernel=2 * stride if stride > 1 else 3, stride=stride, dilation=dil).eval()
        x = torch.randn(2, 3, 64)
        full = conv(x)
        state = conv.init_state(2, x.device, x.dtype)
        outs = []
        for s in range(0, 64, 8):
            y, state = conv.stream(x[..., s : s + 8], state)
            outs.append(y)
        assert torch.allclose(torch.cat(outs, -1), full, atol=1e-5), (stride, dil)


def test_transposed_conv_streaming_equivalence():
    torch.manual_seed(0)
    conv = CausalConvTranspose1d(4, 3, kernel=8, stride=4).eval()
    x = torch.randn(1, 4, 12)
    full = conv(x)
    state = conv.init_state(1, x.device, x.dtype)
    outs = []
    for s in range(0, 12, 3):
        y, state = conv.stream(x[..., s : s + 3], state)
        outs.append(y)
    assert torch.allclose(torch.cat(outs, -1), full, atol=1e-5)


def test_codec_shapes_and_streaming_decoder():
    codec = _small_codec()
    hop = codec.hop
    wav = torch.randn(2, hop * 6)
    z, mu, logvar = codec.encode(wav)
    assert z.shape == (2, 6, 8)
    y = codec.decode(mu)
    assert y.shape == (2, hop * 6)
    state = codec.init_decoder_state(2)
    chunks = []
    for t in range(6):
        out, state = codec.decode_stream(mu[:, t : t + 1], state)
        chunks.append(out)
    assert torch.allclose(torch.cat(chunks, -1), y, atol=1e-4)


def test_codec_losses_backward():
    codec = _small_codec().train()
    wav = 0.1 * torch.randn(2, codec.hop * 60)
    disc = MultiScaleSTFTDiscriminator(scales=((256, 64), (128, 32)))
    total, recon, target, logs = codec_generator_losses(codec, wav, LogMel(24000, n_fft=256, hop=64, n_mels=20), disc)
    total.backward()
    assert torch.isfinite(total) and {"stft", "mel", "kl", "adv", "feat"} <= set(logs)
