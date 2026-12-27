# FormCheck

Real-time exercise form checker using computer vision. FormCheck watches you work out through a webcam, tracks your body part by part, and colours each joint or limb from red (risky form) to yellow (improving) to green (good form), so you can catch mistakes before they turn into injuries.

> **Status:** early development. The core pose-detection and feedback pipeline is being built first. Nothing below should be treated as a finished feature unless it is ticked in the roadmap.

## Why this project

Training alone at home or in the gym means nobody is watching your form. Poor form, repeated over time, can lead to strain and injury. FormCheck aims to give instant, visual feedback for people who work out without a trainer.

## How it works

1. **Pose estimation:** a pre-trained model (MediaPipe Pose) detects body landmarks in each video frame.
2. **Angle calculation:** joint angles (knee, hip, back lean, elbow) are computed from the landmarks.
3. **Form evaluation:** angles are compared against exercise rules (and later an ML classifier trained on labelled data) to produce a score per body part.
4. **Visual feedback:** each body part is drawn on screen in a colour that reflects its score, from red through yellow to green.

## Planned features

- Live skeleton overlay with per-body-part colour feedback
- Rule-based form checking for squat, push-up and bicep curl
- Rep counting
- Post-workout summary
- ML-based form classifier (compared against the rule-based version)
- Browser-based app (runs on-device, so video never leaves your computer or phone)
- Progress tracking over time
- Diet suggestions

## Tech stack

| Area | Tools |
|---|---|
| Pose detection | MediaPipe Pose, OpenCV |
| Data and maths | Python, NumPy, Pandas |
| Machine learning | scikit-learn (later: TensorFlow or PyTorch if needed) |
| Web app | HTML, CSS, JavaScript, MediaPipe JS |
| Tools | Git, Jupyter / Google Colab |

## Project structure

```
formcheck/
├── README.md
├── requirements.txt
├── .gitignore
├── data/            # recorded videos and extracted angle datasets
├── notebooks/       # experiments and model training
├── python/          # prototype: pose detection, angles, rules, training
├── models/          # saved trained models
└── web/             # browser app (HTML, CSS, JS)
```

Folders are added as the project grows.

## Getting started

### Prerequisites

- Python 3.9 to 3.12 (check the MediaPipe documentation for the versions it currently supports)
- A webcam
- Git

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Pushkar-hub-art/Form_Check.git
cd Form_Check

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

Run commands will be added here once the first script is ready, for example:

```bash
python python/pose_detector.py
```

## Roadmap

- [ ] Webcam capture and skeleton overlay
- [ ] Joint angle calculation
- [ ] Rule-based squat checker
- [ ] Red / yellow / green feedback
- [ ] Rep counting
- [ ] Push-up and bicep curl support
- [ ] Dataset collection (correct vs. incorrect form)
- [ ] ML classifier and evaluation
- [ ] Browser-based version
- [ ] Progress tracking
- [ ] Diet module

## Limitations

- A single 2D camera cannot measure depth well, so some mistakes (for example knees caving inward) are hard to detect from the wrong angle.
- Accuracy depends on lighting, camera position, clothing and body visibility.
- Thresholds have not yet been validated by a certified trainer or physiotherapist.

## Disclaimer

FormCheck gives general guidance only. It is **not** medical advice and not a substitute for a qualified coach or physiotherapist. Stop exercising if you feel pain, and consult a professional if you have an injury or health condition.

## Contributing

Suggestions and issues are welcome. If you would like to contribute, open an issue first to discuss what you would like to change.

## License

Add a license before sharing publicly (MIT is a common choice for student projects).

## Author

Pushkar Devkar · www.linkedin.com/in/pushkar-devkar-577050317
