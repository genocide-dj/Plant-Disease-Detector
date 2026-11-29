"""HTTP layer: validate uploads before invoking the model."""
import io
import os
import threading
import warnings
from flask import Flask, jsonify, redirect, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from diseases import PLANTS

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000


def decode_image(stream):
    payload = stream.read(MAX_FILE_BYTES + 1)
    if not payload or len(payload) > MAX_FILE_BYTES:
        raise ValueError('Upload a nonempty image no larger than 10 MB.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(payload)) as probe:
            if probe.format not in {'JPEG', 'PNG'}:
                raise ValueError('Only JPEG and PNG images are supported.')
            if probe.width * probe.height > MAX_PIXELS:
                raise ValueError('Use at most 16 megapixels.')
            probe.verify()
        with Image.open(io.BytesIO(payload)) as image:
            return ImageOps.exif_transpose(image).convert('RGB')


def create_app(engine=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_BYTES + 64 * 1024
    gate = threading.Lock()
    engine_lock = threading.Lock()

    def get_engine():
        nonlocal engine
        with engine_lock:
            if engine is None:
                from inference import Predictor
                engine = Predictor()
            return engine

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = 'Upload is too large. Maximum file size is 10 MB.' if error.code == 413 else error.description
        return jsonify(error=message), error.code

    @app.get('/')
    def home():
        return render_template('home.html', plants=PLANTS)

    @app.get('/policies')
    def policies():
        return render_template('policies.html')

    @app.get('/plant/<plant_key>')
    def plant_detail(plant_key):
        plant = PLANTS.get(plant_key)
        if plant is None:
            return redirect(url_for('home'))
        return render_template('plant.html', plant=plant, plant_key=plant_key)

    @app.get('/healthz')
    def health():
        return jsonify(status='ok')

    @app.get('/readyz')
    def ready():
        try:
            get_engine()
            return jsonify(status='ready')
        except Exception:
            app.logger.exception('Model initialization failed')
            return jsonify(error='Model is unavailable.'), 503

    @app.post('/predict')
    def predict():
        upload = request.files.get('file')
        if upload is None or not upload.filename:
            return jsonify(error='Choose a JPEG or PNG image first.'), 400
        if not gate.acquire(blocking=False):
            return jsonify(error='Another image is being analyzed. Try again shortly.'), 429
        try:
            try:
                image = decode_image(upload.stream)
            except (ValueError, UnidentifiedImageError, OSError, SyntaxError,
                    Image.DecompressionBombError, Image.DecompressionBombWarning):
                return jsonify(error='Invalid image. Upload a JPEG or PNG up to 10 MB and 16 megapixels.'), 400
            try:
                predictor = get_engine()
            except Exception:
                app.logger.exception('Model initialization failed')
                return jsonify(error='Model is unavailable. Please try again later.'), 503
            try:
                return jsonify(predictor.predict(image))
            except Exception:
                app.logger.exception('Prediction failed')
                return jsonify(error='Analysis failed. Please try another image.'), 500
        finally:
            gate.release()

    return app


app = create_app()
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '5000')), debug=False)
