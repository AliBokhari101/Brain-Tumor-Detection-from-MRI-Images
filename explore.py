import h5py

f=h5py.File('D:/ML PROJECT/dataset/1.mat','r')
print(list(f.keys()))
print(list(f['cjdata'].keys()))
print(f['cjdata']['label'][:])
print(f['cjdata']['image'][:].shape)
image = f['cjdata']['image'][:]
print('Min pixel value:', image.min())
print('Max pixel value:', image.max())
print('Data type:', image.dtype)