import skimage.feature
import numpy as np

def extract_features(image):
    hog_features = skimage.feature.hog(image, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    image_uint8 = (image * 255).astype(np.uint8)

    glcm = skimage.feature.graycomatrix(image_uint8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_features = np.array([
        skimage.feature.graycoprops(glcm, 'contrast')[0][0],
        skimage.feature.graycoprops(glcm, 'homogeneity')[0][0],
        skimage.feature.graycoprops(glcm, 'energy')[0][0],
        skimage.feature.graycoprops(glcm, 'correlation')[0][0]
    ])

    lbp = skimage.feature.local_binary_pattern(image_uint8, P=8, R=1, method='uniform')
    lbp_hist, _=np.histogram(lbp, bins=10,range=(0,10))
    lbp_features = lbp_hist.astype(float)

    features=np.concatenate((lbp_features, hog_features, glcm_features))
    return features

def extract_all_features(images):
    features = []
    for image in images:
        features.append(extract_features(image))

    features = np.array(features)
    return features
