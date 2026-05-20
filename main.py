# import geemap
# Map = geemap.Map()
# # 4/1Ab_5qlkSUoLckciq4e9xCF-5gHEp3Mft7cwGXU-Ic1-Wv1ogWM-BEnMjO58

 



# import streamlit as st
# import geemap.foliumap as geemap
# import ee
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# # Initialize Earth Engine
# ee.Initialize()

# # Streamlit page setup
# st.set_page_config(page_title="Satellite Yield Estimator", layout="wide")
# st.title("🌾 Satellite-Based Yield Estimator")
# st.markdown("Use Sentinel-2 data, draw ROI on map, and process it for analysis.")

# # Sidebar controls
# st.sidebar.header("📅 Select Date")
# selected_date = st.sidebar.date_input("Select a date", value=None)

# # Draw map with geemap
# st.subheader("🗺️ Draw Region of Interest (ROI) on the Map")

# Map = geemap.Map(center=[14.607989, -14.531731], zoom=7, add_draw_control=True)
# Map.add_basemap("HYBRID")

# with st.container():
#     Map.to_streamlit(height=500)

# # Function to mask clouds
# def maskS2clouds(image):
#     qa = image.select('QA60')
#     cloudBitMask = 1 << 10
#     cirrusBitMask = 1 << 11
#     mask = qa.bitwiseAnd(cloudBitMask).eq(0).And(qa.bitwiseAnd(cirrusBitMask).eq(0))
#     return image.updateMask(mask).divide(10000)

# # Button to process image
# if st.button("📥 Process Selected ROI"):
#     print("selected_date:",selected_date)
#     # print("Map.user_roi.geometry:",Map.user_roi.geometry())
#     if Map.user_roi is not None and selected_date is not None:
#         with st.spinner("Processing image..."):

#             ROI = Map.user_roi.geometry()
#             year, month, day = selected_date.year, selected_date.month, selected_date.day
#             start_date = ee.Date.fromYMD(year, month, day)
#             end_date = start_date.advance(1, 'month')

#             collection = ee.ImageCollection('COPERNICUS/S2') \
#                 .filterDate(start_date, end_date) \
#                 .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)) \
#                 .filterBounds(ROI) \
#                 .map(maskS2clouds) \
#                 .sort('CLOUDY_PIXEL_PERCENTAGE')

#             image = ee.Image(collection.first())

#             try:
#                 B2_image = geemap.ee_to_numpy(image.select('B2'), region=ROI, default_value=0)

#                 if B2_image is not None:
#                     st.success("✅ Image processed successfully!")

#                     resized = cv2.resize(B2_image.squeeze(), (50, 50), interpolation=cv2.INTER_NEAREST)

#                     fig, ax = plt.subplots()
#                     ax.imshow(resized, cmap='gray')
#                     ax.set_title("Processed B2 Band (50x50)")
#                     ax.axis('off')
#                     st.pyplot(fig)

#                 else:
#                     st.warning("⚠️ No image data available for this region and date.")

#             except Exception as e:
#                 st.error(f"❌ Error: {str(e)}")
#     else:
#         st.warning("⚠️ Please draw a region and select a date first.")

# import streamlit as st
# import geemap.foliumap as geemap
# import ee
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt

# # Initialize Earth Engine
# ee.Initialize()

# # Streamlit page config
# st.set_page_config(page_title="Satellite Yield Estimator", layout="wide")
# st.title("🌾 Satellite-Based Yield Estimator using Sentinel-2")
# st.markdown("Draw a region on the map and select a date to process Sentinel-2 data.")

# # Sidebar: Date input
# st.sidebar.header("📅 Select Date")
# selected_date = st.sidebar.date_input("Select a date", value=None)

# # Draw-enabled map
# st.subheader("🗺️ Step 1: Draw Region of Interest (ROI)")

# Map = geemap.Map(center=[14.607989, -14.531731], zoom=7, add_draw_control=True)
# Map.add_basemap("HYBRID")

# with st.container():
#     Map.to_streamlit(height=500)

# # Cloud masking function for Sentinel-2
# def maskS2clouds(image):
#     qa = image.select('QA60')
#     cloudBitMask = 1 << 10
#     cirrusBitMask = 1 << 11
#     mask = qa.bitwiseAnd(cloudBitMask).eq(0).And(qa.bitwiseAnd(cirrusBitMask).eq(0))
#     return image.updateMask(mask).divide(10000)

# # Process button
# st.subheader("⚙️ Step 2: Process Satellite Image")

# if st.button("📥 Process Selected ROI"):
#     feature = Map.draw_last_feature

#     if feature is not None and selected_date is not None:
#         with st.spinner("Processing image..."):
#             try:
#                 ROI = feature.geometry()

#                 # Date range setup
#                 year, month, day = selected_date.year, selected_date.month, selected_date.day
#                 start_date = ee.Date.fromYMD(year, month, day)
#                 end_date = start_date.advance(1, 'month')

#                 # Filter Sentinel-2 ImageCollection
#                 collection = ee.ImageCollection('COPERNICUS/S2') \
#                     .filterDate(start_date, end_date) \
#                     .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)) \
#                     .filterBounds(ROI) \
#                     .map(maskS2clouds) \
#                     .sort('CLOUDY_PIXEL_PERCENTAGE')

#                 image = ee.Image(collection.first())

#                 if image is None:
#                     st.warning("⚠️ No image found for this time and location.")
#                 else:
#                     # Convert to NumPy array
#                     B2_image = geemap.ee_to_numpy(image.select('B2'), region=ROI, default_value=0)

#                     if B2_image is not None:
#                         st.success("✅ Image processed successfully!")

#                         # Resize to 50x50
#                         resized = cv2.resize(B2_image.squeeze(), (50, 50), interpolation=cv2.INTER_NEAREST)

#                         # Plot using matplotlib
#                         st.subheader("🖼️ Step 3: View Processed Band (B2)")
#                         fig, ax = plt.subplots()
#                         ax.imshow(resized, cmap='gray')
#                         ax.set_title("Processed B2 Band (50x50)")
#                         ax.axis('off')
#                         st.pyplot(fig)

#                     else:
#                         st.warning("⚠️ Unable to extract image data.")
#             except Exception as e:
#                 st.error(f"❌ Error during processing: {str(e)}")
#     else:
#         st.warning("⚠️ Please draw a region and select a date first.")



import streamlit as st
import geemap.foliumap as geemap
import ee
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Initialize Earth Engine
ee.Initialize()

# App config
st.set_page_config(page_title="Satellite Yield Estimator", layout="wide")
st.title("🌾 Satellite-Based Yield Estimator using Sentinel-2")

# Sidebar: Date picker
st.sidebar.header("📅 Step 1: Select Date")
selected_date = st.sidebar.date_input("Select a date")

# Draw-enabled map
st.subheader("🗺️ Step 2: Draw Region of Interest (ROI)")
Map = geemap.Map(center=[14.607989, -14.531731], zoom=7, add_draw_control=True)
Map.add_basemap("HYBRID")
Map.to_streamlit(height=500)

# Store feature in session_state
if 'roi' not in st.session_state:
    st.session_state['roi'] = None

# Confirm drawn ROI
if st.button("✅ Confirm Drawn ROI"):
    feature = Map.draw_last_feature
    if feature is not None:
        st.session_state['roi'] = feature.geometry()
        st.success("Region saved! Now you can process the image.")
    else:
        st.warning("⚠️ Please draw a region on the map before confirming.")

# Cloud masking
def maskS2clouds(image):
    qa = image.select('QA60')
    cloudBitMask = 1 << 10
    cirrusBitMask = 1 << 11
    mask = qa.bitwiseAnd(cloudBitMask).eq(0).And(qa.bitwiseAnd(cirrusBitMask).eq(0))
    return image.updateMask(mask).divide(10000)

# Process satellite image
st.subheader("⚙️ Step 3: Process Image")
if st.button("📥 Process Selected ROI and Date"):
    ROI = st.session_state['roi']
    if ROI is not None and selected_date is not None:
        with st.spinner("Processing image..."):
            try:
                year, month, day = selected_date.year, selected_date.month, selected_date.day
                start_date = ee.Date.fromYMD(year, month, day)
                end_date = start_date.advance(1, 'month')

                collection = ee.ImageCollection('COPERNICUS/S2') \
                    .filterDate(start_date, end_date) \
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)) \
                    .filterBounds(ROI) \
                    .map(maskS2clouds) \
                    .sort('CLOUDY_PIXEL_PERCENTAGE')

                image = ee.Image(collection.first())

                # Convert to NumPy
                B2_image = geemap.ee_to_numpy(image.select('B2'), region=ROI, default_value=0)

                if B2_image is not None:
                    st.success("✅ Image processed successfully!")

                    # Resize to 50x50
                    resized = cv2.resize(B2_image.squeeze(), (50, 50), interpolation=cv2.INTER_NEAREST)

                    # Plot it
                    st.subheader("🖼️ Step 4: View Processed B2 Band")
                    fig, ax = plt.subplots()
                    ax.imshow(resized, cmap='gray')
                    ax.set_title("Processed B2 Band (50x50)")
                    ax.axis('off')
                    st.pyplot(fig)
                else:
                    st.warning("⚠️ No image data found for this region/date.")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    else:
        st.warning("⚠️ Please draw and confirm a region, and select a date.")
