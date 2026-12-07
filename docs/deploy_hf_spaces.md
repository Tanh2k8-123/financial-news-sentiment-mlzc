# Deploying to Hugging Face Spaces (Free Docker Cloud Hosting)

Hugging Face Spaces provides a free **CPU Basic (2 vCPU, 16 GB RAM)** Docker tier with public HTTPS URLs — ideal for serving both classical `scikit-learn` pipelines and quantized **ONNX INT8 Transformer** models without hitting 512 MB memory limits.

---

## Step 1: Create a New Docker Space
1. Sign in to [Hugging Face](https://huggingface.co/) and click **New Space**.
2. Choose:
   * **Space name:** e.g. `financial-news-sentiment-api`
   * **License:** `mit`
   * **SDK:** **Docker** → **Blank** template
   * **Hardware:** **CPU basic (2 vCPU · 16 GB RAM) — Free**
   * **Visibility:** **Public** (so peer reviewers can test your live URL!)

## Step 2: Add Space Frontmatter in the Space's `README.md`
At the very top of your Space repository's `README.md`, add the YAML metadata block (Hugging Face uses `app_port: 7860`, which matches our `Dockerfile`):

```yaml
---
title: Financial News Sentiment API
emoji: 📈
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---
```

## Step 3: Push Code & Model Artifacts
If you trained the Colab ONNX INT8 model (`models/onnx/model_int8.onnx`, ~65 MB), track `.onnx` files with Git LFS:

```bash
git lfs install
git lfs track "*.onnx" "*.bin"
git add .gitattributes
```

Then push to your Hugging Face Space remote:

```bash
git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/financial-news-sentiment-api
git push hf main
```

Hugging Face automatically builds `Dockerfile` and exposes your API at:
`https://<YOUR_HF_USERNAME>-financial-news-sentiment-api.hf.space`

## Step 4: Verify Live Deployment & Capture Proof for Peer Review
Open Swagger UI in your browser:
`https://<YOUR_HF_USERNAME>-financial-news-sentiment-api.hf.space/docs`

Or run the bundled smoke test against your live URL:

```bash
uv run python test.py --url https://<YOUR_HF_USERNAME>-financial-news-sentiment-api.hf.space
```

Take a screenshot of Swagger UI or terminal output and embed it in your GitHub `README.md` so peer reviewers can award full **2/2 Cloud Deployment points** even if the free Space sleeps after 48h of inactivity.

---

## Alternative: Render.com Free Web Service (Docker)
*(Best with classical TF-IDF backend or `google/electra-small-discriminator` INT8 ONNX ~14 MB due to Render's 512 MB free RAM ceiling.)*
1. Connect your GitHub repository on [Render](https://render.com/) → **New Web Service** → **Docker**.
2. Set Environment Variable `PORT=7860` (optional; Render injects `PORT` automatically and our `Dockerfile` honors `${PORT:-7860}`).
3. Verify `GET /health` and `POST /predict` on your `https://<service>.onrender.com` URL.

