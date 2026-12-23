# Deploy StoryLLM for Free (GitHub + Hugging Face Spaces)

Your repo is already configured for **both** GitHub and a **free live server on Hugging Face Spaces** (2 vCPU, **16 GB RAM** free tier — zero credit card required!).

- **On Mac M4 (local):** all 4 chat modes run live (`My Fine-Tuned`, `Base Qwen`, `From Scratch`, `Compare`).
- **On Hugging Face Spaces (Linux CPU):** `From Scratch` (`deploy/storygpt_nano.pt`, 5.3 MB) runs **100% live**, and `My Fine-Tuned` / `Base Qwen` / `Compare` display your real recorded Apple M4 MLX LoRA comparisons (`artifacts/lora_comparison.json`) so recruiters can inspect both phases with zero errors!

---

## Step 1 — Push to GitHub

1. Create a new **empty public repository** on GitHub named `storyllm` (do **not** check "Add README").
2. Run:

```bash
cd /Users/sulaman/Development/LLM
git remote add origin https://github.com/YOUR_USERNAME/storyllm.git
git push -u origin main
```

---

## Step 2 — Deploy Live on Hugging Face Spaces (Free)

1. Go to https://huggingface.co/new-space
2. Settings:
   - **Space name:** `storyllm`
   - **SDK:** `Docker` (Blank)
   - **Hardware:** `CPU basic (free · 2 vCPU · 16 GB RAM)`
   - **Visibility:** `Public`
3. Click **Create Space**, then push the exact same repo straight to HF Spaces:

```bash
cd /Users/sulaman/Development/LLM
git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/storyllm
git push space main
```

*(When prompted for password, paste a Hugging Face **Write** Access Token from https://huggingface.co/settings/tokens.)*

Your `README.md` already has the Docker YAML frontmatter (`sdk: docker`, `app_port: 7860`) and `Dockerfile` is ready to build automatically. Once the build finishes (~2 minutes), your live public portfolio URL will be:

```
https://YOUR_HF_USERNAME-storyllm.hf.space
```

---

## Updating Your Deployed Model Later

After training a stronger `small` model locally:

```bash
uv run python -c "
import shutil, torch
from pathlib import Path
ckpt = torch.load('checkpoints/small/best.pt', map_location='cpu', weights_only=False)
torch.save({'model_state': ckpt['model_state'], 'model_config': ckpt['model_config'], 'step': ckpt['step'], 'val_loss': ckpt['val_loss']}, 'deploy/storygpt_small.pt')
shutil.copy2('checkpoints/small/metrics.json', 'deploy/metrics.json')
shutil.copy2('data/processed/tokenizer.json', 'deploy/tokenizer.json')
"
git add deploy/ artifacts/
git commit -m "Upgrade deployed StoryGPT checkpoint"
git push origin main
git push space main
```
