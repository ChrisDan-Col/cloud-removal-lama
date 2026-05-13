import argparse
import numpy as np
import tensorflow as tf
from keras.models import Model
from tensorflow.keras.optimizers import Adam
from keras.preprocessing import image
from network import Network, dice_loss, dsc
from PIL import Image
import os
import cv2
import sys

parser = argparse.ArgumentParser(description='U-Net cloud mask prediction')
parser.add_argument('input', type=str, help='Path to input satellite image')
parser.add_argument('output_dir', type=str, help='Directory to save the predicted mask')
parser.add_argument('--weights', type=str, default='mask_model.h5',
                    help='Path to model weights (default: mask_model.h5 in the same folder as this script)')
args = parser.parse_args()

# Resolve weights path relative to this script's directory if not absolute
script_dir = os.path.dirname(os.path.abspath(__file__))
weights_path = args.weights if os.path.isabs(args.weights) else os.path.join(script_dir, args.weights)

if not os.path.exists(weights_path):
    print(f'ERROR: Model weights not found at {weights_path}')
    print('Download or train a model and place the .h5 file at that path.')
    sys.exit(1)


def load_image(img_path, show=False):
    img = image.load_img(img_path, target_size=(512, 512))
    img_orig = image.load_img(img_path)
    img_tensor = image.img_to_array(img)
    w, h = img_orig.size
    img_tensor = np.expand_dims(img_tensor, axis=0)
    img_tensor /= 255.
    return img_orig, img_tensor, w, h


# Load model
model = Network()
model.compile(optimizer=Adam(learning_rate=5e-4), loss=dice_loss, metrics=[dsc])
model.load_weights(weights_path)

# Load image
img_orig, img_tensor, w, h = load_image(args.input)
name = os.path.splitext(os.path.basename(args.input))[0]

# Predict
pred = model.predict(img_tensor)

os.makedirs(args.output_dir, exist_ok=True)

# Save original image and predicted mask
out_img = image.array_to_img(pred[0])
out_img = out_img.resize((w, h), Image.BICUBIC)

image.save_img(os.path.join(args.output_dir, name + '.png'), image.img_to_array(img_orig))
image.save_img(os.path.join(args.output_dir, name + '_mask.png'), image.img_to_array(out_img))

print(f'Mask saved to: {os.path.join(args.output_dir, name + "_mask.png")}')
