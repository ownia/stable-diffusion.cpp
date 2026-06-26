# How to Use

DreamLite is a compact SDXL-style UNet (`DreamLiteUNetModel`) text-to-image model
that pairs a depthwise-separable convolution UNet with a Qwen3-VL text encoder and a
tiny (TAESD-style) VAE. Two variants are published:

- **DreamLite-base** – full model, supports classifier-free guidance.
- **DreamLite-mobile** – distilled variant intended to run with a single forward pass
  (set `--cfg-scale 1` and a small step count).

The weights of the two variants are identical; only the recommended sampling settings
differ, so both load as the same model in stable-diffusion.cpp.

## Download weights

A DreamLite checkpoint is a diffusers folder containing:

- `unet/diffusion_pytorch_model.safetensors` – the diffusion model
- `text_encoder/model.safetensors` – Qwen3-VL text encoder
- `vae/diffusion_pytorch_model.safetensors` – AutoencoderTiny (TAESD) VAE

You can convert each component to GGUF (recommended) or pass the safetensors directly.

## Convert weights

Convert the diffusion model (optionally quantizing):

```sh
./bin/sd-cli -M convert -m DreamLite-base/unet/diffusion_pytorch_model.safetensors -o dreamlite-unet-Q8_0.gguf --type q8_0 -v
```

Convert the Qwen3-VL text encoder:

```sh
./bin/sd-cli -M convert -m DreamLite-base/text_encoder/model.safetensors -o dreamlite-qwen3vl-Q8_0.gguf --type q8_0 -v
```

The VAE is tiny and can be used directly as a safetensors file, or converted:

```sh
./bin/sd-cli -M convert -m DreamLite-base/vae/diffusion_pytorch_model.safetensors -o dreamlite-vae.gguf -v
```

## Examples

Text-to-image (DreamLite-base):

```sh
./bin/sd-cli \
  --diffusion-model dreamlite-unet-Q8_0.gguf \
  --llm dreamlite-qwen3vl-Q8_0.gguf \
  --vae dreamlite-vae.gguf \
  -p "a cinematic photo of a red panda wearing a tiny wizard hat" \
  --cfg-scale 4.0 \
  --steps 28 \
  -W 1024 -H 1024 \
  -o dreamlite.png -v
```

DreamLite-mobile (distilled, single-branch, few steps, no CFG):

```sh
./bin/sd-cli \
  --diffusion-model dreamlite-mobile-unet-Q8_0.gguf \
  --llm dreamlite-qwen3vl-Q8_0.gguf \
  --vae dreamlite-vae.gguf \
  -p "a cinematic photo of a red panda wearing a tiny wizard hat" \
  --cfg-scale 1.0 \
  --steps 8 \
  -W 1024 -H 1024 \
  -o dreamlite-mobile.png -v
```

## Notes

- DreamLite uses a `FlowMatchEulerDiscreteScheduler` with dynamic timestep shifting
  (`base_shift=0.5`, `max_shift=1.16`); the shift is computed automatically from the
  generation resolution. `--flow-shift` can still be used to override it.
- The model conditions on the **last** hidden state of Qwen3-VL with the
  text-to-image chat template; a fixed prompt prefix (`[Generate]: `) is applied
  internally.
- During sampling the latents are concatenated with a conditioning image latent
  along the width axis (a side-by-side "diptych"); for plain text-to-image the
  conditioning half is zeros and only the left half of the UNet output is used.
- The VAE is an `AutoencoderTiny` with `scaling_factor=1.0` and `shift_factor=0.0`,
  so latents are passed to/from the VAE without additional scaling.
```