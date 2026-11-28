import cv2
import opencv

image_path = "cat.jpeg"
image = cv2.imread(image_path)
# cv2.imshow("cat", image)
# cv2.waitKey()

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

cat_face_cascade = cv2.CascadeClassifier(cascade_path)
