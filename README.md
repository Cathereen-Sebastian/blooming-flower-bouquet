# Blooming Particle Bouquet

A first playable prototype inspired by the reference: a pink 3D point-cloud bouquet, slow rotation, soft glow, and a blue particle butterfly.

## Requirements
- Python 3.10+
- Windows / macOS / Linux with a working OpenGL graphics driver

## Setup (Windows PowerShell)
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

## Controls
- `SPACE`: pause / resume
- `ESC`: quit

## Notes
This is the first visual prototype. The current flowers are procedural 3D petal point clouds (not pasted photos). Next improvements: true petal-by-petal blooming, a more anatomically convincing butterfly, improved paper mesh/ribbon, and adjustable camera/rotation.
