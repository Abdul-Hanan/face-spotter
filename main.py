import cv2
import numpy as np
import requests
import os

# --- Project Details ---
PROJECT_REPO_NAME = "face-spotter"
PROJECT_DESCRIPTION = "Detects faces in an image using Haar cascades, drawing bounding boxes."

def main():
    print(f"--- {PROJECT_REPO_NAME} ---")
    print(PROJECT_DESCRIPTION)

    # --- Configuration ---
    # Publicly available image URL for testing. Choose an image with clear faces.
    sample_image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Haar_cascade_face_detection.png/600px-Haar_cascade_face_detection.png"
    output_filename = "face_detection_output.png"
    
    # Path to the Haar cascade XML file. OpenCV typically installs these with the package.
    # We use cv2.data.haarcascades to get the path to these bundled files.
    haar_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

    # --- 1. Image Acquisition ---
    print(f"\nAttempting to download sample image from: {sample_image_url}")
    try:
        response = requests.get(sample_image_url, stream=True)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        
        # Read the image data into a NumPy array
        image_array = np.asarray(bytearray(response.raw.read()), dtype="uint8")
        
        # Decode the image array into an OpenCV image format
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image from URL. It might not be a valid image format.")
        
        print("Sample image downloaded and decoded successfully.")
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Could not download image from '{sample_image_url}'. Please check your internet connection or the URL.")
        print(f"Details: {e}")
        return
    except ValueError as e:
        print(f"ERROR: Problem processing the downloaded image: {e}")
        return
    except Exception as e:
        print(f"An unexpected error occurred during image acquisition: {e}")
        return

    # --- 2. Load Haar Cascade Classifier ---
    print(f"Attempting to load Haar cascade classifier from: {haar_cascade_path}")
    face_cascade = cv2.CascadeClassifier(haar_cascade_path)
    
    if face_cascade.empty():
        print(f"ERROR: Could not load Haar cascade classifier from '{haar_cascade_path}'.")
        print("This typically means the XML file is missing or corrupted.")
        print("Ensure 'opencv-python' is installed correctly and its data files are accessible.")
        return
    
    print("Haar cascade classifier loaded successfully.")

    # --- 3. Preprocessing for Detection ---
    # Convert to grayscale as Haar cascades work on single-channel images
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Equalize histogram to improve contrast, which can help detection in varying lighting
    gray_image = cv2.equalizeHist(gray_image)

    # --- 4. Face Detection ---
    print("\nPerforming face detection...")
    
    # detectMultiScale parameters:
    # - image: Grayscale image.
    # - scaleFactor: How much the image size is reduced at each image scale.
    #   (e.g., 1.1 means scale down by 10% each time).
    # - minNeighbors: How many neighbors each candidate rectangle should have to retain it.
    #   Higher values result in fewer detections but with higher quality.
    # - minSize: Minimum possible object size. Objects smaller than this are ignored.
    # - flags: Mode of operation (e.g., cv2.CASCADE_SCALE_IMAGE).
    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # --- 5. Draw Bounding Boxes on Original Image ---
    num_faces = len(faces)
    print(f"Detected {num_faces} face(s).")

    if num_faces > 0:
        for (x, y, w, h) in faces:
            # Draw a green rectangle (BGR format) with thickness 2 around each detected face
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    else:
        print("No faces detected in the image.")

    # --- 6. Save Visual Output ---
    try:
        cv2.imwrite(output_filename, image)
        print(f"Processed image with detections saved to: {output_filename}")
    except Exception as e:
        print(f"ERROR: Could not save the output image to '{output_filename}': {e}")
        print("Please check write permissions or if the filename is valid.")

    print("\n--- Script finished ---")

if __name__ == "__main__":
    main()