# Flash ComfyUI Latent Nodes

A focused collection of non-destructive latent-processing nodes for [ComfyUI](https://github.com/Comfy-Org/ComfyUI). The package uses ComfyUI's standard custom-node interface and PyTorch operations already available in a ComfyUI installation. It does not install models, contact external services, or change global PyTorch random state.

## Included nodes

| Node | Purpose |
| --- | --- |
| **Flash Latent Scale** | Multiply latent amplitude while preserving the original latent metadata. |
| **Flash Latent Resize** | Resize width and height; also resize the temporal dimension for video latents. Attached `noise_mask` data is kept aligned. |
| **Flash Latent Blend** | Linearly blend two latents. The second latent is resized and batch-broadcast to match the first. |
| **Flash Latent Masked Blend** | Blend a second latent over the first where a ComfyUI mask is white. Supports standard image masks and video masks. |
| **Flash Latent Noise** | Add deterministic Gaussian or uniform noise, or blend toward generated noise using a local seed. |
| **Flash Latent Normalize** | Normalize root-mean-square (RMS) amplitude per sample or independently per channel. Zero latents remain finite and zero. |
| **Flash Latent Sharpen** | Apply an unsharp-mask high-pass operation in latent space. |
| **Flash Latent Statistics** | Return minimum, maximum, mean, population standard deviation, and RMS as numeric outputs. |

All processing nodes return a new latent dictionary and do not mutate the input dictionary or its `samples` tensor. Extra latent metadata is retained. For two-input blend nodes, metadata is taken from the first latent.

## Installation

1. Open your ComfyUI `custom_nodes` directory.
2. Clone this repository into it:

   ```bash
   git clone https://github.com/flashhez777/comfyui-latent-nodes.git
   ```

3. Restart ComfyUI.
4. Find the nodes under the **Flash/Latent** categories, or search for `Flash Latent`.

No additional Python packages are required beyond the PyTorch runtime included with ComfyUI.

## Latent formats

Image latents use the standard `[B, C, H, W]` layout. Video latents use `[B, C, T, H, W]`. Operations that align two latents require the same rank and channel count. A secondary batch of size one is broadcast to match the primary batch; other incompatible batch sizes are reported as clear errors.

The resize node uses bilinear interpolation by default for image latents and maps that choice to trilinear interpolation for video latents. Its `temporal_scale` input only affects 5D video latents. Resizing keeps an attached ComfyUI `noise_mask` aligned with the output dimensions.

## Noise behavior

- **Add**: `output = input + noise × strength`.
- **Blend**: `output = lerp(input, noise, strength)`.
- **Gaussian** noise is standard normal; **uniform** noise is sampled in `[-1, 1]`.
- The same seed, device, shape, dtype, distribution, and settings produce the same result. Noise generation uses a local `torch.Generator` and does not reseed the global RNG.

## Masked blend behavior

White mask values select the second latent; black values retain the first latent. Gray values interpolate between them. The mask is clamped to `[0, 1]`, resized to the primary latent, and can be multiplied by the `strength` control. Standard `[B, H, W]` and `[B, 1, H, W]` masks are supported for image latents and broadcast across the temporal axis for video latents. Explicit video masks can use `[B, 1, T, H, W]`.

## Development and tests

The tensor operations are isolated in `latent_ops.py`, so they can be tested without booting the ComfyUI server.

```bash
python -m pip install pytest torch
python -m pytest -q
```

The tests cover 2D and video latent shapes, metadata preservation, deterministic noise, mask broadcasting, edge cases, and numeric diagnostics.

## License

GPL-3.0-only. See [LICENSE](LICENSE).
