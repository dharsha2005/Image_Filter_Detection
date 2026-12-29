from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import os
import secrets
import numpy as np

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')  
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  
app.config['SHARPNESS_THRESHOLD'] = 50.0  
app.config['PROCESSED_FOLDER'] = os.path.join(os.getcwd(), 'processed')  

for directory in ('UPLOAD_FOLDER', 'PROCESSED_FOLDER'):
    os.makedirs(app.config[directory], exist_ok=True)


@app.route('/uploads/<filename>', endpoint='uploads')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/processed/<filename>', endpoint='processed')
def processed_file(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename)

class ImageQualityCheck:
    def __init__(self, image_path, min_resolution=(640, 480), sharpness_threshold=50.0):
        self.image_path = image_path
        self.min_resolution = min_resolution  
        self.sharpness_threshold = sharpness_threshold  

    def check_resolution(self):
        """Check if the image meets the minimum resolution requirement."""
        with Image.open(self.image_path) as img:
            width, height = img.size
            if width < self.min_resolution[0] or height < self.min_resolution[1]:
                return False, f"Image resolution is too low ({width}x{height}). Minimum required is {self.min_resolution[0]}x{self.min_resolution[1]}."
            return True, f"Resolution OK ({width}x{height})."

    def calculate_sharpness(self):
        """Calculate the sharpness of the image using the Laplacian method."""
        image = cv2.imread(self.image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return 0.0
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        sharpness = laplacian.var() 
        return sharpness

    def check_sharpness(self):
        """Check if the image sharpness meets the threshold."""
        sharpness = self.calculate_sharpness()
        if sharpness < self.sharpness_threshold:
            return False, f"Image sharpness is too low ({sharpness:.2f}). Minimum required is {self.sharpness_threshold}."
        return True, f"Sharpness OK ({sharpness:.2f})."

    def evaluate_image_quality(self):
        """Evaluate the overall quality of the image based on resolution and sharpness."""
        resolution_status, resolution_message = self.check_resolution()
        sharpness_status, sharpness_message = self.check_sharpness()

        results = {
            "resolution_check": resolution_message,
            "sharpness_check": sharpness_message,
            "overall_quality": "Pass" if resolution_status and sharpness_status else "Fail",
            "original_image": os.path.basename(self.image_path),
        }

        return results

def detect_and_circle_filters(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width, _ = image.shape
    total_area = height * width

    filter_thresholds = {
        "Sepia": ((20, 100, 100), (30, 255, 200)),
        "Black and White": ((0, 0, 0), (180, 50, 80)),
        "Blue Filter": ((100, 150, 50), (130, 255, 255)),
        "Green Filter": ((35, 100, 50), (85, 255, 255)),
        "Red Filter": ((0, 100, 100), (10, 255, 255)),
        "Red Filter High": ((170, 100, 100), (180, 255, 255)),
        "Warm Filter": ((10, 150, 150), (35, 255, 255)),
        "Cool Filter": ((90, 150, 150), (130, 255, 255)),
        "Purple Filter": ((130, 100, 50), (160, 255, 255)),
        "Orange Filter": ((15, 150, 150), (25, 255, 255)),
        "Pink Filter": ((160, 100, 100), (170, 255, 255)),
        "Yellow Filter": ((25, 150, 150), (35, 255, 255)),
        "Teal Filter": ((85, 150, 150), (100, 255, 255)),
        "Brown Filter": ((10, 150, 50), (20, 255, 150)),
        "Magenta Filter": ((140, 100, 100), (160, 255, 255)),
        "Cyan Filter": ((80, 150, 150), (100, 255, 255)),
        "Olive Filter": ((30, 100, 50), (50, 150, 150)),
        "Amber Filter": ((15, 200, 150), (25, 255, 255)),
    }

    detected_filters = []
    # A pixel may belong to several overlapping HSV ranges. Count it once.
    covered = np.zeros((height, width), dtype=bool)
    min_pixels = max(2, int(np.ceil(total_area * 0.01)))
    for name, (low, high) in filter_thresholds.items():
        mask = cv2.inRange(hsv_image, np.array(low), np.array(high))
        if cv2.countNonZero(mask) < min_pixels:
            continue
        detected_filters.append(name)
        covered |= mask != 0

    contours, _ = cv2.findContours(covered.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        cv2.circle(image, (int(x), int(y)), int(radius), (0, 255, 0), 2)

    filter_percentage = float(covered.mean() * 100) if total_area else 0.0
    return image, detected_filters, filter_percentage

@app.route('/')
def welcome():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)

        file = request.files['file']

        if file and file.filename != '':
            name = secure_filename(file.filename)
            if not name or os.path.splitext(name)[1].lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
                return 'Choose a PNG, JPEG or WebP image.', 400
            filename = secrets.token_hex(12) + os.path.splitext(name)[1].lower()
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            image = cv2.imread(file_path)
            if image is None:
                os.remove(file_path)
                return 'The uploaded image could not be decoded.', 400
            processed_image, detected_filters, filter_percentage = detect_and_circle_filters(image)

            processed_image = cv2.resize(processed_image, (640, 480))
            processed_file_path = os.path.join(app.config['PROCESSED_FOLDER'], f'processed_{filename}')
            cv2.imwrite(processed_file_path, processed_image)

            quality_checker = ImageQualityCheck(file_path, sharpness_threshold=app.config['SHARPNESS_THRESHOLD'])
            results = quality_checker.evaluate_image_quality()

            return render_template('index2.html', results=results, detected_filters=", ".join(detected_filters), 
                                   filter_percentage=f"{filter_percentage:.2f}", 
                                   uploaded_image=filename, processed_image=f'processed_{filename}')

        else:
            flash('No selected file')
            return redirect(request.url)

    return render_template('index2.html') 

if __name__ == '__main__':
    app.run()
