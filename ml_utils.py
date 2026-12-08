import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray

def extract_hog_features(images):
    """Extract the same HOG descriptors used in the Colab training notebook."""
    images = np.asarray(images)
    if images.ndim == 3:
        images = np.expand_dims(images, axis=0)
    features = []
    for image in images:
        image = np.asarray(image, dtype=np.float32)
        if image.max() > 1.0:
            image = image / 255.0
        gray = rgb2gray(image)
        feature = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )
        features.append(feature)
    return np.asarray(features, dtype=np.float32)
