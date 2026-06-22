# face-spotter

Detects faces in an image using Haar cascades, drawing bounding boxes.

## What it Does

This script downloads a sample image, applies a pre-trained Haar cascade classifier to detect human faces, draws green bounding boxes around the detected faces, and saves the result to an output image file.

It's designed to run on headless servers without a graphical user interface, making sure no display windows are opened.

## Requirements

You'll need Python 3 installed. The project relies on the following libraries:

*   `opencv-python` (for computer vision functionalities)
*   `numpy` (for numerical operations, especially with image arrays)
*   `requests` (to download the sample image from a URL)

## How to Run

1.  **Clone the repository (or save the `main.py` script):**
    ```bash
    git clone https://github.com/your-username/face-spotter.git # If it were a real repo
    cd face-spotter
    ```
    (Or simply save the `main.py` content to a file named `main.py` in an empty directory).

2.  **Install dependencies:**
    Create a `requirements.txt` file with the contents provided in `REQUIREMENTS_TXT` and install them:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the script:**
    ```bash
    python main.py
    ```

## Output

Upon successful execution, the script will:
*   Print status messages to the console.
*   Save an image named `face_detection_output.png` in the same directory as the script. This image will contain the original content with green bounding boxes drawn around any detected faces.