# Prosper Face Detector

A web application that finds Prosper's face in a photo. You upload a picture or take one with your camera, and a yellow box with a confidence score is drawn around the face it recognises.

**Live site (Vercel):** https://prosper-face-detection.vercel.app

**Repository:** https://github.com/gyamfiprosper820-dotcom/prosper-face-detection.git

## About the project

- **Dataset:** 221 photos of Prosper, alone and in groups, labelled by hand on the Ultralytics Platform (67 for training, 14 for validation, 15 for testing). The photos are private and are not included in this repository.
- **Classes:** `Prosper` (Prosper's's face).
- **Model:** YOLO26n (Ultralytics), trained for 100 epochs at an image size of 640 on a cloud GPU on the Ultralytics Platform
- **Export:** ONNX, full precision, so it runs in the browser
- **Website:** hand-built with HTML, CSS and JavaScript. The model runs in the browser with ONNX Runtime Web, so photos never leave the user's device.
- **Features:** photo upload, camera capture, a confidence slider, a "best match only" option and a thorough scan that also checks zoomed-in parts of the photo so that small faces are found
- **Hosting:** Vercel, deployed from this repository

## Model results (validation set)

| Metric    | Score |
|-----------|-------|
| mAP50     | 67.4% |
| mAP50-95  | 45.9% |
| Precision | 61.0% |
| Recall    | 89.3% |

## Repository structure

- `model/` - the trained model (`facial-detection2.onnx`)
- `index.html`, `style.css`, `script.js` - the website

## Run it locally

Serve the folder with a local server (for example VS Code Live Server, or `python -m http.server 8000`) and open `index.html`. Opening the file directly will not work, because browsers block reading the model file.

## Author

PROSPER GYAMFI LACANIBE