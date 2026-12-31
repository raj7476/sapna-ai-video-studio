# Sapna AI Video Studio

A small FastAPI app for dividing a story into consecutive one-minute scenes.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Deploy on Render

Create a Python web service from this repository. The included `render.yaml` is a Blueprint configuration.

## Video generation status

Render hosts the web app and story-splitting API. It does not provide the GPU needed to run large open-weight video models. Actual generation requires a separately hosted GPU inference server with a compatible ComfyUI workflow. Set `COMFYUI_URL` on the Render service to its private/reachable base URL after that service is configured. No Gemini API key is used by the story-splitting feature.
