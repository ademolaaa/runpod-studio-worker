# Deploy RunPod Serverless RTX 4090 + MuseTalk 1.5 Worker

This deploys the dedicated GPU lip-sync worker that drives your **short real/AI-generated presenter base video clip** in native **1080p** at ~**25–30+ FPS** (around **\$0.80–\$1.20 per 1-hour sermon video** when running on RunPod Serverless RTX 4090).

Zero local GPU or local Docker installation is required. RunPod builds the container remotely straight from GitHub.

---

## Step 1: Push `runpod_worker/` to a GitHub Repository

Create a GitHub repository (or push this workspace repo) containing:

- `runpod_worker/Dockerfile`
- `runpod_worker/handler.py`
- `runpod_worker/requirements.txt`

RunPod needs the build context directory pointed at `runpod_worker` (or the root of a repo containing those files).

---

## Step 2: Create the RunPod Serverless Endpoint

1. Log in to **https://www.runpod.io/** and add billing credit (e.g. \$10 gives ~8–10 full 1-hour sermons).
2. Left menu → **Serverless** → **New Endpoint**.
3. Choose **Custom** → **Connect GitHub Repo**:
   - Select your repo and branch.
   - Set **Dockerfile Path** to `runpod_worker/Dockerfile` (and **Build Context** to `runpod_worker` if asked).
4. Configure Compute & Scaling:
   - **GPU**: Select **24 GB** → check **RTX 4090** (or **RTX 4090 / L40S / A5000** fallback so queue waits stay near 0s).
   - **Active Workers**: `0` (costs **\$0.00/month** while idle!).
   - **Max Workers**: `3` (matches your VPS parallel chunk dispatcher for fast 1-hour renders).
   - **Idle Timeout**: `15` seconds (keeps warm GPU loaded between chunks without wasting money after render completes).
   - **Execution Timeout**: `300` seconds.
   - **Container Disk**: `30` GB (holds PyTorch, MMLab, and MuseTalk 1.5 baked weights).
5. Click **Deploy Endpoint**. RunPod will automatically build the Docker image once (takes ~10–15 minutes on first build).

---

## Step 3: Paste Credentials Into Gospel Studio

1. In RunPod Serverless, copy your **Endpoint ID** (e.g., `abc123xyz789`).
2. Go to RunPod **Settings → API Keys** → create a key (`rpa_...`).
3. Open your Gospel Studio Dashboard (`http://169.58.182.92:8080/`) → Step 3 **Video Production** → **⚡ RunPod Serverless RTX 4090 + MuseTalk 1.5**:
   - Paste **RunPod API Key** + **Endpoint ID** and click **Save & Test Connection**.
   - Upload your short **Base Presenter Video Clip (.mp4, 5–20 seconds)** once (e.g. filmed on your phone at chest-up studio framing or generated once in Kling / Google Flow / Veo with subtle natural preaching hand gestures & blinking — NO voice required in the base clip!).
4. Render any 30-second test or full 1-hour sermon directly from Step 3 or AutoPilot!
