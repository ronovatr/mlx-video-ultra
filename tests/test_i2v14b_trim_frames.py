"""I2V-14B condition tensors must cover gen_frames, not just num_frames.

--trim-first-frames extends the denoising latent by N extra temporal
positions (N*4 pixel frames). The I2V-14B path channel-concats a VAE-encoded
condition video `y` with that latent. If `y` is built from the pre-trim
frame count, T disagrees and mx.concatenate crashes.

These tests do not import mlx so they can run without Apple Silicon.
"""

from pathlib import Path

GENERATE_PY = (
    Path(__file__).resolve().parents[1]
    / "mlx_video"
    / "models"
    / "wan_2"
    / "generate.py"
)


def test_i2v14b_condition_video_and_mask_use_gen_frames():
    src = GENERATE_PY.read_text()
    assert "mx.zeros((3, gen_frames - 1, height, width))" in src
    assert "mx.ones((1, gen_frames, h_latent, w_latent))" in src
    assert "mx.zeros((1, gen_frames - 1, h_latent, w_latent))" in src
    # Pre-fix used num_frames here; that disagrees with t_latent when trim>0.
    assert "mx.zeros((3, num_frames - 1, height, width))" not in src


def test_gen_frames_latent_matches_i2v14b_mask_reshape():
    vae_t = 4
    for num_frames, trim in ((81, 0), (81, 1), (81, 2), (17, 1)):
        assert (num_frames - 1) % vae_t == 0
        gen_frames = num_frames + trim * vae_t
        t_latent = (gen_frames - 1) // vae_t + 1
        # I2V-14B repeats the first mask frame 4x, then reshapes by 4.
        mask_t = (4 + (gen_frames - 1)) // 4
        assert mask_t == t_latent
        wrong_t = (4 + (num_frames - 1)) // 4
        if trim > 0:
            assert wrong_t != t_latent
