import os
import h5py
import numpy as np
import skimage.transform
from m2_preprocess import preprocess_image


def load_dataset(folder_path):
    images = []
    labels = []

    file_list = os.listdir(folder_path)


    for filename in file_list:
        filepath = os.path.join(folder_path, filename)
        f = h5py.File(filepath, 'r')

        image = f['cjdata']['image'][:]
        resized = skimage.transform.resize(image, (512, 512))
        label = f['cjdata']['label'][:][0,0]
        result = preprocess_image(image)
        images.append(result)
        labels.append(label)

    images = np.array(images)
    labels = np.array(labels)


    return images, labels

images, labels = load_dataset('D:/ML PROJECT/dataset')