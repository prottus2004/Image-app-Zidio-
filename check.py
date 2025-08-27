import os

file_path = 'data\coco2017\val2017\val2017\00000449919.jpg'

if os.path.exists(file_path):
    print("File exists.")
else:
    print("File does not exist.")
