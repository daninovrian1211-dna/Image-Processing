import cv2
import numpy as np
# Membaca Citra
images=[cv2.imread("Median Filter 1.jpg"),cv2.imread("Median Filter 2.jpg"), cv2.imread("Adaptive Filter 1.jpg"), cv2.imread("Adaptive Filter 2.jpg"), cv2.imread("PMD Filter 1.jpg"), cv2.imread("Median Filter 2.jpg") ]
# convert to RGB
for i in range(len(images)):
    image = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
    # reshape the image to a 2D array of pixels and 3 color values (RGB)
    pixel_values = image.reshape((-1, 3))
    # convert to float
    pixel_values = np.float32(pixel_values)
    print(pixel_values.shape)
    # define stopping criteria
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    # number of clusters (K)
    k = 4
    _, labels, (centers) = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    # convert back to 8 bit values
    centers = np.uint8(centers)
    # flatten the labels array
    labels = labels.flatten()
    # convert all pixels to the color of the centroids
    segmented_image = centers[labels.flatten()]
    # reshape back to the original image dimension
    segmented_image = segmented_image.reshape(image.shape)
    if i < 2:
        cv2.imshow(f'K-Means Median Filter {i + 1}', segmented_image)
        cv2.imwrite(f'K-Means Median Filter {i + 1}.jpg', segmented_image)
    elif 1 < i < 4:  # Gunakan 'elif' untuk kondisi selain 'if'
        cv2.imshow(f'K-Means Adaptive Filter {i - 1}', segmented_image)
        cv2.imwrite(f'K-Means Adaptive Filter {i - 1}.jpg', segmented_image)
    else:
        cv2.imshow(f'K-Means PMD Filter {i - 3}', segmented_image)
        cv2.imwrite(f'K-Means PMD Filter {i - 3}.jpg', segmented_image)
cv2.waitKey(0)


