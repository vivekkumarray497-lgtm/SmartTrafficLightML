# Smart Traffic Light Management System Using Machine Learning

A Flask-based smart traffic management application that combines computer vision, vehicle tracking, traffic-density analysis, and adaptive signal control to demonstrate how machine learning can support smarter intersections.

## Key Features

- Browser-camera support for local and HTTPS cloud deployments
- Editable server camera registry in `camera_config.py` for USB cameras, reachable RTSP/IP streams, and test video files
- Dashboard selector for switching between configured server camera sources
- YOLO-based detection of cars, motorcycles, buses, trucks, auto-rickshaws and pedestrians
- YOLO-World detection for ambulance and fire-truck priority
- Consecutive-frame emergency confirmation with Yellow and All-Red clearance before emergency Green
- Camera-direction assignment supports North/South/East/West single-approach mode or Intersection Auto-Zones, which estimates approach counts from YOLO box centres in a centered full-junction image
- Consistent traffic-density classification including zero-traffic state and adaptive green-time selection
- Vehicle tracking and approximate speed estimation
- Queue and waiting indicators
- A legacy 14-feature Red/Yellow/Green signal-state classifier plus a separate traffic-priority ML model
- Modern dark, responsive dashboard with live vehicle statistics and density
- Four-direction signal status, adaptive green duration, and countdown-to-re-evaluation
- Reference-style traffic analytics dashboard with a live four-way junction map, vehicle-category counters, traffic-history chart, and camera-based motion/stop-time meters
- Upload MP4/MOV/AVI/MKV/WEBM/M4V traffic clips to Colab and run the same YOLO + ByteTrack + emergency-detection pipeline over sampled video frames
- Uploaded-video progress, processed-frame counts, annotated video preview, and Stop/Reset controls in the dashboard
- Auto/Manual demonstration mode with manual direction selection
- Ambulance and fire-truck emergency alerts (police excluded from emergency priority)
- Configurable browser/server cameras with editable North/South/East/West direction
- Traffic history chart backed by recorded CSV samples
- Live dashboard updates and traffic-history CSV logging
- Manual emergency test/reset controls
- Mobile-friendly dashboard

## Emergency detector configuration

The default `yolov8s-worldv2.pt` model is a zero-shot open-vocabulary fallback; it is **not a dedicated ambulance-trained model**, so it may confuse ambulances with buses or trucks. For dependable emergency recognition, provide weights trained with the target classes.

- `EMERGENCY_MODEL_PATH`: path to the emergency model weights.
- `EMERGENCY_MODEL_TYPE=world`: use YOLO-World (default).
- `EMERGENCY_MODEL_TYPE=custom`: load the supplied trained weights with Ultralytics YOLO. The model's class names must include `ambulance` and/or `fire truck`.
- `EMERGENCY_DEBUG=1`: log the loaded model/classes, raw detections, confidence values, and inference errors.

Example for a trained weights file:
```bash
EMERGENCY_MODEL_PATH=models/emergency_best.pt
EMERGENCY_MODEL_TYPE=custom
EMERGENCY_DEBUG=1
```

Setting custom mode without a valid trained weights file will not improve detection; the file must actually exist and be trained for these emergency classes.

## How the System Works

For cloud deployment, the browser captures the camera frame and sends it to Flask for processing.

```text
Browser Camera
    -> Flask Frame API
    -> OpenCV and YOLO Vehicle Detection
    -> Traffic Density and Direction Estimation
    -> Adaptive Signal Controller
    -> Dashboard State and Annotated Frame
```

The emergency path uses YOLO-World to look for **ambulance** and **fire truck** candidates. Overlapping candidates from the full-frame and crop passes are deduplicated, and a candidate is marked **POSSIBLE** until the same emergency type/direction is detected across consecutive frames. Only a confirmed candidate activates emergency priority. Emergency priority is limited to ambulances and fire trucks; ordinary trucks and police vehicles are not assigned this priority. Confidence is the model's raw score, not a guarantee of real-world accuracy.

The Random Forest prediction form is a separate model demonstration. Live signal timing is handled by the adaptive controller rather than being presented as a Random Forest prediction.

## Run Locally on Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

## Cloud Deployment

The included `Procfile` uses Gunicorn with one worker because the live traffic state, tracker, and controller are stored in process memory.

```bash
gunicorn --workers 1 --threads 4 --timeout 120 run:app
```

For cloud browser-camera access, deploy over HTTPS and select **Start Camera** on the dashboard. Public HTTP sites may not be allowed to access the browser camera.

### Add a camera in code

Edit `camera_config.py` and add another dictionary to `CAMERAS`:

```python
{
    "id": "east_ip_camera",
    "name": "East Road Camera",
    "source": "rtsp://USERNAME:PASSWORD@CAMERA_IP:554/stream1",
    "direction": "East",
},
```

Use `0`, `1`, etc. for USB camera indices, a reachable RTSP/HTTP stream URL for an IP camera, or a video file path for testing. Replace the sample URL and credentials with values from your camera; do not commit real passwords to a public repository. Set `ACTIVE_CAMERA_ID` to the source you want selected at startup. The dashboard's **Configured Server Cameras** selector switches between entries. For a single-road camera, set direction to the approach it watches. For an overhead/full-junction view, set direction to `Intersection` to split detections into four image-centred zones. The junction should be close to the image centre; this is a visual zone estimate, not calibrated lane tracking. Only one server-side camera source is active at a time; the browser camera path is separate. Cloud hosts cannot access a webcam physically attached to your personal computer, and IP streams must be reachable from the host.

## Upload and Analyze a Traffic Video

The dashboard includes an **Upload Traffic Video** panel. Start the Flask app in Colab, open its HTTPS Cloudflare URL, unlock the dashboard with the private control PIN, choose a video, and click **Analyze Uploaded Video**. The video is saved temporarily in the Colab runtime and processed by the same YOLO vehicle/pedestrian detector, tracker, traffic-density calculation, and ambulance/fire-truck detector used by the live camera. The annotated sampled frames are streamed back through `/video_feed`; the dashboard refreshes vehicle counts, quadrant counts, signal status, density, and traffic history while analysis runs.

- Supported file extensions: MP4, MOV, AVI, MKV, WEBM and M4V.
- Default upload limit: 90 MB (`TRAFFIC_MAX_UPLOAD_MB` can be set before Flask starts, up to 500 MB; public tunnel/proxy limits may be lower).
- The analyzer samples up to approximately five frames per source-video second to reduce Colab processing load while retaining tracker continuity. Progress shows sampled frames and decoded source frames.
- Select **Full Intersection (Auto-Zones)** for an overhead video covering the whole junction with the intersection near the image centre. Select North, South, East or West for a video that shows one approach only.
- Click **Stop / Reset Video** to stop processing and clear the active video session. Temporary uploaded files are deleted after processing.
- The reported counts describe the latest sampled frame, while the traffic-history chart records the sequence of analyzed samples. They are not a deduplicated total of every unique vehicle that appeared throughout the entire clip.
- Video upload and stop actions require both the dashboard CSRF token and private control PIN. Keep the Colab runtime running while the upload is analyzed.

### Colab upload notes

A browser upload through a public tunnel is subject to the tunnel/provider's request-size and connection limits. For a large clip, trim or compress it to a smaller MP4 before uploading. The server stores uploads under `data/uploaded_videos/` temporarily and removes them when analysis finishes.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `/` | Main dashboard |
| `/api/frame` | Process a browser-camera frame |
| `/api/state` | Read current traffic and signal state |
| `/api/dashboard` | Read live vehicle breakdown, camera approach, per-direction signal phases, traffic-flow metrics, and video-analysis progress |
| `/api/video/upload` | Upload a traffic video and start background YOLO analysis (CSRF + control PIN required) |
| `/api/video/status` | Read uploaded-video analysis status and progress |
| `/api/video/stop` | Stop the active uploaded-video session and reset video metrics (CSRF + control PIN required) |
| `/api/health` | Check server/model health |
| `/api/history` | Read recent traffic history for dashboard chart |
| `/api/mode` | Switch between Auto and Manual demonstration modes |
| `/api/manual-control` | Select a manual green direction while Manual mode is enabled |
| `/api/control` | Manual emergency test/reset control |
| `/api/camera/reset` | Reset live metrics after camera stop |
| `/api/cameras` | List configured server camera sources without exposing stream URLs |
| `/api/cameras/select` | Select a configured server camera by ID |
| `/video_feed` | Local server webcam stream |
| `/predict` | Random Forest prediction form |

## Improving and evaluating the tabular model

Run the model comparison from the repository root after installing requirements:

```bash
python src/train_model.py
```

The script compares Extra Trees, Random Forest, Gradient Boosting, and HistGradientBoosting using expanding-window time-series cross-validation on the first 80% of timestamp-sorted records. It evaluates the selected candidate on the fixed 20% holdout and replaces `model/random_forest_model.pkl` only if that candidate beats the current model on that holdout. The detailed comparison, class report, and confusion matrix are written to `reports/model_evaluation.json`.

Important: this is the separate tabular `signal_status` prediction task, not live camera accuracy. The included dataset has 2,000 rows, and the average traffic-volume, vehicle-count, and speed values are very similar across Red, Yellow, and Green labels. This suggests the current labels may not encode a strong learnable relationship with the supplied features, so a model-algorithm change alone may not deliver a meaningful accuracy increase. Do not relabel data just to inflate the score; use verified signal-state records or clearly documented ground-truth labels.

For live-camera accuracy, evaluate predictions against manually annotated frames/video (vehicle classes, bounding boxes, and emergency labels). The live confidence percentage shown on the dashboard is detector confidence, not verified end-to-end accuracy. Emergency recognition in particular needs representative ambulance/fire-truck images and video with correct labels to train and validate dedicated weights.

## Improving vehicle detection in crowded traffic

The live browser camera requests up to 1280×720, sends the source frame at up to 1280 pixels wide, and uses JPEG quality 0.82 to avoid the earlier 800-pixel downscale. The default single-pass YOLO tracker profile remains confidence threshold 0.22, image size 960, NMS IoU 0.50, and maximum 500 detections. On a GPU-backed Colab runtime, set `TRAFFIC_IMAGE_SIZE=1280` before starting Flask to let YOLO retain more detail for small and distant vehicles. If inference becomes too slow, return to 960. The dashboard reports the actual input frame size and per-frame processing time so the trade-off can be checked.

An optional four-crop dense-scene pass is available through `TRAFFIC_TILED_INFERENCE=1`, but it is disabled by default because loading a second YOLO model and scanning four crops can increase memory use and frame latency on limited Colab GPUs. Enable it only after measuring the baseline and confirming that the runtime has sufficient GPU memory and processing headroom. The scan starts when at least three vehicles are detected in the full frame, maps crop boxes back to the original frame, and removes overlapping duplicate boxes.

Tuning options include `TRAFFIC_DETECTION_CONF`, `TRAFFIC_IMAGE_SIZE`, `TRAFFIC_DETECTION_IOU`, `TRAFFIC_MAX_DETECTIONS`, `TRAFFIC_TILED_INFERENCE`, `TRAFFIC_TILED_TRIGGER`, `TRAFFIC_TILE_CONF`, and `TRAFFIC_TILE_IMAGE_SIZE`. Lower confidence can add false positives; larger image sizes and crop inference add latency. Vehicles fully hidden behind other vehicles cannot be recovered from a single camera view. Camera angle, distance, lighting, resolution and local training data still determine detection quality. Test against labelled traffic footage before claiming improved accuracy.

## Model and Evaluation Notes

The application uses a YOLO vehicle detector (custom weights if trained and promoted; otherwise COCO YOLO11n) plus a separate pedestrian detector when the custom vehicle model has no person class, and YOLO-World's text-prompt capability for ambulance and fire-truck detection. Emergency detection evaluates the full frame first, then falls back to a configurable number of vehicle crops (four by default) only when the full-frame pass finds no emergency class. Crop inference uses a lower confidence threshold and higher image resolution to improve detection of small or distant emergency vehicles. This avoids repeated crop inference when a full-frame emergency candidate is already present. A candidate label is not the same as confirmed emergency priority; priority requires consecutive-frame confirmation. Detection quality can vary with camera angle, distance, lighting, occlusion, and image quality. Consecutive-frame confirmation and overlapping-box deduplication help stabilize emergency decisions, but they do not guarantee perfect classification. Set `EMERGENCY_CROP_LIMIT=0` to disable crop fallback or increase it for more recall at the cost of latency. Crop fallback can still add processing time when the full-frame pass misses an emergency vehicle. If model loading fails temporarily, the detector retries after a short cooldown instead of retrying on every frame.

Vehicle speed is an estimate and depends on camera placement and calibration; it is not intended for enforcement. This project is an academic prototype and should be tested with representative day/night footage and fail-safe controls before any real-world signal deployment.

## Quick Regression Checks

After installing the requirements, run the focused emergency-detector tests and Python syntax checks:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src run.py
```

For the final camera demo, verify the behavior with a clear ambulance clip, a fire-truck clip, an ordinary bus/truck, and a police vehicle. A candidate label alone must not trigger priority; check that the emergency banner appears only after consecutive-frame confirmation.

## References

- [Ultralytics YOLO-World documentation](https://docs.ultralytics.com/models/yolo-world)
- [Ultralytics object-detection training guide](https://docs.ultralytics.com/tasks/detect)


## Emergency detector training

The current emergency fallback uses YOLO-World, which is a zero-shot open-vocabulary detector. Its confidence score is not a measured accuracy percentage. For a dedicated emergency model, fine-tune the repository's YOLO11n weights using the public Roboflow **Fire Truck & Ambulance Detection** dataset (version 5, 2,456 labelled images: 1,720 train, 491 validation and 245 test images, CC BY 4.0). Dataset attribution: **s Workspace**. Dataset page: https://universe.roboflow.com/s-workspace-kc9f0/fire-truck-ambulance-detection. The training script promotes weights only when the held-out test mAP@50 reaches 0.80 and both required emergency classes have test metrics.

The training script keeps ambulance, fire-truck, police-car, towing-truck and normal-vehicle labels separate; only ambulance and fire-truck are mapped to emergency priority by the application.

In Colab, set a Roboflow API key privately (do not commit it), install `requirements-emergency-training.txt`, and run `python src/train_emergency_detector.py`. The script trains on the dataset train split and evaluates the held-out test split. It writes `reports/emergency_model_evaluation.json` and promotes `model/emergency_vehicle_detector.pt` only when test mAP@50 is at least 0.80 and both ambulance and fire-truck classes have test metrics. A failed gate leaves the current application weights unchanged.

The detector now requires a model score of at least 35% on the current frame and at least two matching above-threshold detections in the recent-frame window before it can activate emergency GREEN. Lower scores remain visible as weak candidates but cannot activate priority. The threshold is a conservative operating gate, not a claim that the classifier is 35% accurate. Tune it only after reviewing the new model's held-out precision/recall and separate road-camera tests.

## End-to-end operational accuracy validation

The dashboard's **Overall Traffic System Accuracy** uses human-verified camera samples. It remains unavailable until at least 50 independently reviewed samples have been recorded.

1. Run the dashboard in **Auto** mode and start the camera.
2. For a distinct scene, independently review the camera image and choose the correct traffic density, priority direction, emergency class and signal phase in the **Validate This Camera Result** panel.
3. Save one sample only after the reviewer has checked the scene. Do not copy the AI output into the ground-truth fields.
4. Collect varied scenes (different traffic levels, directions, lighting and weather). Avoid repeatedly recording almost identical consecutive frames.
5. A sample is correct only when all four outputs match the human-verified labels. Component scores are reported separately. Emergency-class accuracy is withheld until at least five positive emergency scenes and five no-emergency scenes have been labelled.

The result estimates performance on the reviewed validation samples only. It is not a guarantee of performance at every junction and does not certify the system as safe for live road deployment. A larger, independently reviewed test set (preferably 200+ diverse samples) is recommended before reporting a deployment claim.

## Four-class traffic vehicle detector training

The application uses the built-in YOLO11n COCO model by default. To fine-tune a project-specific detector for car, bike/motorcycle, bus, truck and auto-rickshaw, use the public Roboflow **Vehicle detection** dataset (release 1, 2,741 images, CC BY 4.0; attribution: Shubhams Workspace). The training script consolidates source labels into five project categories, requires all five to appear in train/validation/test and evaluates the held-out test split. When a custom vehicle model is loaded, the base COCO model remains available as a separate pedestrian-only detector.

In Colab, clone/pull this repository, install the optional training dependencies with `pip install roboflow pyyaml`, set `ROBOFLOW_API_KEY` privately, and run `python src/train_vehicle_detector.py`. The script writes `reports/traffic_vehicle_detector_evaluation.json`. It copies `model/traffic_vehicle_detector.pt` into the application only when held-out test mAP@50 is at least 0.80 and all five classes have test metrics; otherwise the built-in model remains active. mAP@50 is an object-detection metric, not overall traffic-system accuracy.

Dataset page: https://universe.roboflow.com/shubhams-workspace-wokrm/vehicle-detection-eckrb-cppsf

## Signal transition and camera coverage safeguards

A direction change now follows the demonstration sequence **Yellow (3 seconds) → All Red (1 second) → next Green**. Emergency priority and manual direction changes use the same clearance sequence; the dashboard reports emergency priority as active only after the emergency direction has actually received Green. App startup and camera reset/disconnect enter an All-Red safe hold. If no valid camera frame arrives for 3 seconds, the server-side feed monitor resets signal state to All Red; browser-camera heartbeats prevent an unavailable server webcam from overriding a working browser feed. Manual and emergency controls are rejected until a fresh camera frame exists. These timings are project-demo defaults, not a certified traffic-signal controller or an approved road-safety timing plan.

A single-approach camera is assigned to its configured road direction. In `Intersection` Auto-Zones mode, the camera must cover the complete junction with the intersection near the frame centre; detections are grouped by the quadrant containing each vehicle centre. This provides a directional estimate for a full-junction demo, but does not replace calibrated lane ROIs or separate cameras where roads overlap, occlude one another, or extend beyond the image.

## API request protection

All dashboard POST requests under `/api/` require the session CSRF token issued with the dashboard page. Control-changing routes (mode, manual direction, emergency override, camera reset, camera selection, browser-frame processing, video upload/stop, and validation submissions) also require a private control PIN. If `TRAFFIC_CONTROL_TOKEN` is not set, Flask generates a random PIN at startup and prints it once in the server console. Enter it in the dashboard's **Dashboard control PIN** field and select **Unlock Controls**. The PIN is not written to GitHub. Refreshing the page clears the PIN from the browser.

For a stable HTTPS deployment, configure a persistent secret and secure cookies before starting Flask:

```bash
export FLASK_SECRET_KEY="a-long-random-secret-stored-outside-the-repository"
export TRAFFIC_CONTROL_TOKEN="a-separate-long-random-control-secret"
export COOKIE_SECURE=1
```

The PIN is a shared bearer secret, not individual user accounts, roles, audit identity or a full authentication system. Do not expose control routes publicly or connect this academic prototype to live road hardware without a separately managed authenticated control plane, access controls, fail-safe interlocks and qualified safety review.

## Model training workflow

The GitHub Actions **Train and evaluate traffic models** workflow is manual-only. Run it from the repository Actions tab when you intentionally want to retrain the tabular models. It uploads the evaluation reports, trained `.pkl` files and generated policy-training CSV as an artifact; it does not commit model binaries back to `main`. The YOLO vehicle/emergency training scripts remain Colab/GPU workflows and require a private Roboflow API key.


## Model metric distinction

Run the legacy signal-state model comparison from the repository root after installing requirements:

```bash
python src/train_model.py
```

This task predicts the dataset's Red/Yellow/Green `signal_status` column. It compares Extra Trees, Random Forest, Gradient Boosting, and HistGradientBoosting using expanding-window time-series cross-validation on the first 80% of timestamp-sorted records, then reports the final 20% as a chronological holdout. It writes the model comparison, class report, and confusion matrix to `reports/model_evaluation.json`. The saved artifact is named `model/random_forest_model.pkl` for backwards compatibility; the selected estimator may be a different classifier.

The current 2,000-row dataset has almost identical average traffic features across Red, Yellow, and Green labels. For example, the correlation between the encoded signal label and traffic volume, average speed, car count, truck count, and bike count is close to zero. This explains why the signal-state classifier performs near the three-class chance baseline. Changing hyperparameters cannot reliably fix labels that do not carry a learnable signal. The legacy signal-state accuracy must not be represented as live camera accuracy.

The project also contains a separate traffic-priority model. Train it with:

```bash
python src/train_policy_model.py
```

That script generates LOW/MEDIUM/HIGH labels using the documented traffic-pressure formula, trains candidate classifiers, and evaluates them on a later chronological holdout. The current checked-in evaluation reports 95.5% held-out **policy agreement** on 400 records. This means the model reproduces the generated formula labels; it is not independently observed road accuracy, live vehicle-detection accuracy, or signal-state accuracy. The dashboard now presents this metric separately from the legacy signal-state score so that the two tasks are not confused.

For a genuine increase in Red/Yellow/Green signal-state accuracy, collect timestamped camera observations and independently verify the actual signal phase and corresponding traffic conditions. Keep these records separate until reviewed; never copy model predictions into ground-truth labels.