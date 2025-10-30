import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import keras
import os
import random

# Load model
model = keras.saving.load_model('Model/model.keras')
imageSize = (128, 128)

music_directory = "Music_Tracks"


def display_random_tracks(mood):
    
    music_files_fol = os.path.join(music_directory, mood)

    music_files = os.listdir(music_files_fol) 

    st.subheader(f'Your Current mood is :green[{mood}]')

    for track in music_files:
        track_path = os.path.join(music_files_fol, track) 
        st.audio(track_path)


####################################### generate UI using streamlit ####################################################

# Add title
st.markdown("<h2 style='text-align: center;'>Facial Expressions Detection using CNN </h2>", unsafe_allow_html=True)
st.header('', divider='rainbow')

# Open Camera
image = st.camera_input('get image', on_change=None, disabled=False, label_visibility="hidden")

if image:
    # Get Prediction

    # Convert the PIL Image to a numpy array
    img_array = np.array(Image.open(image))

    # Resize Image
    img_resized = tf.image.resize(img_array, imageSize)
    img_scaled = img_resized / 255

    # Expand image dimensions
    img_expandDims = np.expand_dims(img_scaled, 0)

    # Get prediction
    Pred_Val = model.predict(img_expandDims)

    # Get predicted class index
    flattened_array = Pred_Val[0]
    valuelist = flattened_array.tolist()
    max_value = np.max(valuelist)
    index_of_max_value = valuelist.index(max_value)

    # Display predicted class and corresponding random music tracks
    if index_of_max_value == 0:
        display_random_tracks('Anger')
    elif index_of_max_value == 1:
        display_random_tracks('Fear')
    elif index_of_max_value == 2:
        display_random_tracks('Happy')
    elif index_of_max_value == 3:
        display_random_tracks('Neutral')
    elif index_of_max_value == 4:
        display_random_tracks('Sad')

