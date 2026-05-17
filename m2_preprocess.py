import skimage
import numpy as np




def preprocess_image(image):
    resized = skimage.transform.resize(image, (128, 128))
    normalized=(resized - resized.min()) / (resized.max() - resized.min())

    return normalized


def preprocess_all(images):
    processed = []

    for image in images:
        result = preprocess_image(image)
        processed.append(result)

    processed = np.array(processed)
    return processed

