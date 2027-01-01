# Installation

## Requirements

- Python 3.10 or newer
- One of these systems:
    - Windows. On ARM computers, use Python 3.11 or newer
    - Linux, on Intel/AMD or ARM64
    - macOS 15 or newer on Apple Silicon. Intel Macs are not supported
- A webcam, if you want to run the live examples

## Install

### With pip

We recommend a virtual environment, so the package and its dependencies stay separate from your other projects.

=== "Windows"

    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    pip install detectors-world
    ```

=== "Linux and macOS"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install detectors-world
    ```

### With another package manager

Run the command inside a project you have already created with that tool:

=== "uv"

    ```bash
    uv add detectors-world
    ```

=== "Poetry"

    ```bash
    poetry add detectors-world
    ```

=== "PDM"

    ```bash
    pdm add detectors-world
    ```

=== "Pipenv"

    ```bash
    pipenv install detectors-world
    ```

=== "pixi"

    ```bash
    pixi add python
    pixi add --pypi detectors-world
    ```

### With conda

The package isn't on conda-forge, because MediaPipe isn't either. Create a conda environment, then use pip inside it:

```bash
conda create -n detectors-world python=3.13 pip
conda activate detectors-world
pip install detectors-world
```

Don't add OpenCV from conda to the same environment, so that only one copy of `cv2` is installed.

### What gets installed

You also get MediaPipe, NumPy and OpenCV, which you can import as `cv2`.

## Check the installation

```bash
python -c "import detectors_world; print(detectors_world.__version__)"
```

This prints the installed version.

## First run

Each detector downloads its model the first time you create it, so your first run needs an internet connection. Later runs use the saved copy. See [Models and Offline Use](../guides/models.md) to control where models are stored.

MediaPipe prints a few `INFO` and `WARNING` lines when a model loads. These are normal and can be ignored.

## Linux servers and Docker

Systems without a desktop can be missing the OpenGL libraries that MediaPipe and OpenCV need. If you see `libGLESv2.so.2: cannot open shared object file`, install them on Debian or Ubuntu:

```bash
sudo apt install libgl1 libegl1 libgles2
```

Alpine Linux images don't work, because MediaPipe has no build for them. Use a Debian or Ubuntu image.

## Next step

Continue to the [Quick Start](quickstart.md).
