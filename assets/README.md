# Preview Banners (`assets/`)

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

All preview cards are `1280×640` PNGs (`< 1 MB`) rendered deterministically at `2×` (`2560×1280`) with vendored OFL fonts (`assets/fonts/`) and X-safe bottom clearance:

- **`backdrop-obsidian-infinity.jpg`** — Base obsidian-and-cobalt infinity backdrop art.
- **`social-preview.png`** — Evergreen, number-free, mobile-first card for **GitHub Repository Settings → General → Social preview** (`y <= 548px` bottom clearance).
- **`preview-banner.png`** — Primary live-receipts README hero banner embedded at Line 1 of `README.md` (`y <= 565px` bottom clearance), populated directly from `ENGINE_PIN.json`.
- **`fonts/`** — Vendored Space Grotesk (`SpaceGrotesk-{Bold,Medium,Regular}.ttf`, SIL OFL 1.1 in `SpaceGrotesk-OFL.txt`) and JetBrains Mono (`JetBrainsMono[wght].ttf`, SIL OFL 1.1 in `JetBrainsMono-OFL.txt`).

Re-render both PNGs locally (CPU-only, zero network calls):

```bash
python3 scripts/render_muse_glimmer_banners.py \
  --mode social-preview \
  --backdrop assets/backdrop-obsidian-infinity.jpg \
  --out assets/social-preview.png

python3 scripts/render_muse_glimmer_banners.py \
  --mode preview-banner \
  --backdrop assets/backdrop-obsidian-infinity.jpg \
  --pin ENGINE_PIN.json \
  --out assets/preview-banner.png
```
