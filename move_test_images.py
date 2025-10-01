import os
import shutil

test_dir = r'dataset/test'
for fname in os.listdir(test_dir):
    if fname.endswith('_test.jpg'):
        label = fname.split('_')[0]
        src = os.path.join(test_dir, fname)
        dst_dir = os.path.join(test_dir, label)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, fname)
        shutil.move(src, dst)
        print(f'Moved {src} -> {dst}')
