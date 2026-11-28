
import cv2

# Завантаження зображень
image = cv2.imread("cat.jpeg")
glasses = cv2.imread("glasses.png", cv2.IMREAD_UNCHANGED)

# Перевірка завантаження файлів
if image is None:
    raise FileNotFoundError("Не вдалося завантажити cat.jpeg")

if glasses is None:
    raise FileNotFoundError("Не вдалося завантажити glasses.png")

# Завантаження XML-файлу для розпізнавання котячого обличчя
cascade_path = "haarcascade_frontalcatface_extended.xml"
cat_face_cascade = cv2.CascadeClassifier(cascade_path)

if cat_face_cascade.empty():
    raise FileNotFoundError("Не вдалося завантажити XML-файл")

# Перетворення зображення на відтінки сірого
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Розпізнавання обличчя кота
faces = cat_face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=3,
    minSize=(30, 30)
)

if len(faces) == 0:
    raise Exception("Обличчя кота не знайдено!")

# Вибір найбільшого знайденого обличчя
x, y, w, h = max(faces, key=lambda face: face[2] * face[3])

# Зміна розміру окулярів відповідно до обличчя
glasses_width = int(w * 1.15)
glasses_height = int(
    glasses.shape[0] * glasses_width / glasses.shape[1]
)

glasses = cv2.resize(
    glasses,
    (glasses_width, glasses_height)
)

# Визначення позиції окулярів
x_offset = x + (w - glasses_width) // 2
y_offset = y + int(h * 0.30)

# Обмеження області накладання межами зображення
x1 = max(0, x_offset)
y1 = max(0, y_offset)
x2 = min(image.shape[1], x_offset + glasses_width)
y2 = min(image.shape[0], y_offset + glasses_height)

# Відповідна область окулярів
gx1 = x1 - x_offset
gy1 = y1 - y_offset
gx2 = gx1 + (x2 - x1)
gy2 = gy1 + (y2 - y1)

overlay = glasses[gy1:gy2, gx1:gx2]
roi = image[y1:y2, x1:x2]

# Накладання окулярів з урахуванням прозорості
if overlay.shape[2] == 4:
    alpha = overlay[:, :, 3] / 255.0

    for channel in range(3):
        roi[:, :, channel] = (
            alpha * overlay[:, :, channel]
            + (1 - alpha) * roi[:, :, channel]
        ).astype("uint8")
else:
    roi[:, :, :] = overlay[:, :, :3]

# Збереження результату
cv2.imwrite("cat_with_glasses.jpg", image)

# Відображення результату
cv2.imshow("Cat with glasses", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
